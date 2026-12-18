import json
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

import config as C
from model import FocalLoss, build_model
from preprocess import kfold_splits, load_index, make_holdout_split, make_loader


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = C.USE_AMP and DEVICE.type == "cuda"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_optimizer(model):
    backbone = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]

    return torch.optim.AdamW(
        [{"params": backbone, "lr": C.LR * C.BACKBONE_LR_MULT}, {"params": head, "lr": C.LR}],
        lr=C.LR, betas=C.BETAS, weight_decay=C.WEIGHT_DECAY,
    )


def run_epoch(model, loader, criterion, optimizer=None, scaler=None):
    train = optimizer is not None
    model.train(train)
    total_loss, y_true, y_pred = 0.0, [], []

    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)

        with torch.set_grad_enabled(train), torch.autocast(DEVICE.type, enabled=AMP):
            logits = model(x)
            loss = criterion(logits, y)

        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss.item() * x.size(0)
        y_true.append(y.cpu())
        y_pred.append(logits.argmax(1).cpu())

    y_true, y_pred = torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()
    return total_loss / len(y_true), (y_true == y_pred).mean(), f1_score(y_true, y_pred, average="macro")


def save_split(run_dir, train, val, test):
    run_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(run_dir / "train.csv", index=False)
    val.to_csv(run_dir / "val.csv", index=False)
    test.to_csv(run_dir / "test.csv", index=False)


def fit(train_df, val_df, run_dir, model_overrides=None):
    set_seed(C.SEED)
    model = build_model(model_overrides).to(DEVICE)

    criterion = FocalLoss()
    optimizer = make_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=C.EPOCHS)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=AMP)

    train_loader = make_loader(train_df, shuffle=True, augment=C.AUGMENT)
    val_loader = make_loader(val_df, shuffle=False)

    best_f1, history = -1.0, []
    print(f"\n=== {run_dir.name} | train {len(train_df)} | val {len(val_df)} | {DEVICE} ===")

    for epoch in range(1, C.EPOCHS + 1):
        t0 = time.time()
        tr_loss, tr_acc, tr_f1 = run_epoch(model, train_loader, criterion, optimizer, scaler)
        va_loss, va_acc, va_f1 = run_epoch(model, val_loader, criterion)
        scheduler.step()

        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, train_f1=tr_f1,
                            val_loss=va_loss, val_acc=va_acc, val_f1=va_f1))
        print(f"epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} f1 {va_f1:.4f} | {time.time() - t0:.0f}s")

        if va_f1 > best_f1:
            best_f1 = va_f1
            torch.save({"state_dict": model.state_dict(), "model_cfg": model.cfg, "epoch": epoch,
                        "val_f1": va_f1}, run_dir / "best.pt")

    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    with open(run_dir / "model_cfg.json", "w") as f:
        json.dump(model.cfg, f, indent=2)

    print(f"best val macro-F1 {best_f1:.4f}")
    return run_dir / "best.pt"


def main():
    df = load_index()
    out = C.OUTPUT_DIR

    if C.RUN_HOLDOUT:
        for ts in C.HOLDOUT_TEST_SIZES:
            run_dir = out / f"holdout_{int(ts * 100)}"
            train, val, test = make_holdout_split(df, ts)
            save_split(run_dir, train, val, test)
            fit(train, val, run_dir)

    if C.RUN_ABLATION:
        train, val, test = make_holdout_split(df, 0.20)
        for name, overrides in C.ABLATIONS.items():
            run_dir = out / f"ablation_{name}"
            save_split(run_dir, train, val, test)
            fit(train, val, run_dir, overrides)

    if C.RUN_KFOLD:
        for fold, train, val, test in kfold_splits(df):
            run_dir = out / "kfold" / f"fold_{fold:02d}"
            save_split(run_dir, train, val, test)
            fit(train, val, run_dir)


if __name__ == "__main__":
    main()
