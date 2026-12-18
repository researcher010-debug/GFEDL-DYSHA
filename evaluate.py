import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import confusion_matrix

import config as C
from model import GFEDLDysHA
from preprocess import make_loader


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
METRICS = ["Accuracy", "Precision", "Recall", "F1-Score", "MCC", "Specificity"]


def load_model(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    cfg = dict(ckpt["model_cfg"], pretrained=False)
    model = GFEDLDysHA(cfg).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


@torch.no_grad()
def predict(model, df):
    y_true, y_pred = [], []
    for x, y in make_loader(df, shuffle=False):
        with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
            logits = model(x.to(DEVICE, non_blocking=True))
        y_true.append(y)
        y_pred.append(logits.argmax(1).cpu())
    return torch.cat(y_true).numpy(), torch.cat(y_pred).numpy()


def safe_div(a, b):
    return a / b if b else 0.0


def compute_metrics(y_true, y_pred):
    """Returns (per-class table with an Average row, overall accuracy, confusion matrix). Values in %."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(C.CLASSES)))
    total = cm.sum()
    rows = []

    for i, name in enumerate(C.CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn

        prec = safe_div(tp, tp + fp)
        rec = safe_div(tp, tp + fn)
        mcc = safe_div(tp * tn - fp * fn, np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))))

        rows.append({
            "Class": name,
            "Accuracy": safe_div(tp + tn, total),
            "Precision": prec,
            "Recall": rec,
            "F1-Score": safe_div(2 * prec * rec, prec + rec),
            "MCC": mcc,
            "Specificity": safe_div(tn, tn + fp),
        })

    table = pd.DataFrame(rows)
    avg = table[METRICS].mean().to_dict()
    table = pd.concat([table, pd.DataFrame([{"Class": "Average", **avg}])], ignore_index=True)
    table[METRICS] = (table[METRICS] * 100).round(2)

    overall = round(100 * np.trace(cm) / total, 2)
    return table, overall, cm


def plot_confusion(cm, path, title):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    ax.set_xticks(range(len(C.CLASSES)), C.CLASSES)
    ax.set_yticks(range(len(C.CLASSES)), C.CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def evaluate_run(run_dir, include_train=False):
    model = load_model(run_dir / "best.pt")
    results = {}

    parts = {"test": pd.read_csv(run_dir / "test.csv")}
    if include_train:
        parts["train"] = pd.concat([pd.read_csv(run_dir / "train.csv"), pd.read_csv(run_dir / "val.csv")])

    for part, df in parts.items():
        table, overall, cm = compute_metrics(*predict(model, df))
        table.to_csv(run_dir / f"metrics_{part}.csv", index=False)
        plot_confusion(cm, run_dir / f"confusion_{part}.png", f"{run_dir.name} ({part})")

        print(f"\n{run_dir.name} - {part}  |  overall accuracy {overall:.2f}%")
        print(table.to_string(index=False))
        results[part] = (table, overall)

    return results


def macro_row(table, overall):
    avg = table.set_index("Class").loc["Average"]
    return {"Accuracy": overall, "Precision": avg["Precision"], "Recall": avg["Recall"],
            "F1-Score": avg["F1-Score"], "Specificity": avg["Specificity"]}


def evaluate_holdout():
    for ts in C.HOLDOUT_TEST_SIZES:
        run_dir = C.OUTPUT_DIR / f"holdout_{int(ts * 100)}"
        if (run_dir / "best.pt").exists():
            evaluate_run(run_dir, include_train=C.EVAL_TRAIN_SET)


def evaluate_ablation():
    runs = {f"Without {k}": C.OUTPUT_DIR / f"ablation_{k}" for k in C.ABLATIONS}
    runs["Full Proposed Model"] = C.OUTPUT_DIR / "holdout_20"
    rows = []

    for name, run_dir in runs.items():
        if not (run_dir / "best.pt").exists():
            continue
        table, overall = evaluate_run(run_dir)["test"]
        m = macro_row(table, overall)
        rows.append({"Configuration": name, **{k: m[k] for k in ["Accuracy", "Precision", "Recall", "F1-Score"]}})

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(C.OUTPUT_DIR / "ablation_summary.csv", index=False)
        print("\nAblation\n" + df.to_string(index=False))


def evaluate_kfold():
    fold_dirs = sorted((C.OUTPUT_DIR / "kfold").glob("fold_*"))
    rows = []

    for run_dir in fold_dirs:
        if not (run_dir / "best.pt").exists():
            continue
        table, overall = evaluate_run(run_dir)["test"]
        rows.append({"Fold": run_dir.name, **macro_row(table, overall)})

    if not rows:
        return

    df = pd.DataFrame(rows)
    cols = ["Accuracy", "Precision", "Recall", "F1-Score", "Specificity"]
    k = len(df)
    mean, sd = df[cols].mean(), df[cols].std(ddof=1)
    half = stats.t.ppf(0.975, k - 1) * sd / np.sqrt(k)

    summary = pd.DataFrame([
        {"Fold": "Mean", **mean.round(2).to_dict()},
        {"Fold": "SD", **sd.round(2).to_dict()},
        {"Fold": "95% CI", **{c: f"{mean[c] - half[c]:.2f}-{mean[c] + half[c]:.2f}" for c in cols}},
    ])
    df = pd.concat([df.round(2), summary], ignore_index=True)
    df.to_csv(C.OUTPUT_DIR / "kfold_summary.csv", index=False)
    print("\nK-fold\n" + df.to_string(index=False))


def main():
    if C.RUN_HOLDOUT:
        evaluate_holdout()
    if C.RUN_ABLATION:
        evaluate_ablation()
    if C.RUN_KFOLD:
        evaluate_kfold()


if __name__ == "__main__":
    main()
