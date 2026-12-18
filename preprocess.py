import hashlib
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.transforms as T
from skimage.filters import threshold_sauvola
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

import config as C


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
INDEX_FILE = C.CACHE_DIR / "index.csv"


def sauvola_binarize(img):
    """Returns ink = 255, background = 0."""
    if img.mean() < 127:
        img = 255 - img

    h, w = img.shape
    win = min(C.SAUVOLA_WINDOW, (min(h, w) // 2) * 2 - 1)

    if win < 3:
        _, ink = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return ink

    t = threshold_sauvola(img, window_size=win, k=C.SAUVOLA_K)
    return ((img < t) * 255).astype(np.uint8)


def morphology(ink):
    if C.MORPH_KERNEL <= 1:
        return ink
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (C.MORPH_KERNEL, C.MORPH_KERNEL))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, k)
    return cv2.morphologyEx(ink, cv2.MORPH_OPEN, k)


def deskew(ink):
    coords = cv2.findNonZero(ink)
    if coords is None or len(coords) < 10:
        return ink

    angle = cv2.minAreaRect(coords)[-1]
    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90
    if abs(angle) < 0.5 or abs(angle) > C.MAX_SKEW_DEG:
        return ink

    h, w = ink.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)


def deslant(ink):
    m = cv2.moments(ink, binaryImage=True)
    if abs(m["mu02"]) < 1e-2:
        return ink

    slant = float(np.clip(m["mu11"] / m["mu02"], -C.MAX_SLANT, C.MAX_SLANT))
    h, w = ink.shape
    M = np.float32([[1, slant, -0.5 * h * slant], [0, 1, 0]])
    return cv2.warpAffine(ink, M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)


def min_max(img):
    """Eq. 1, returned as uint8 for compact caching."""
    x = img.astype(np.float32)
    x = (x - x.min()) / (x.max() - x.min() + 1e-8)
    return (x * 255).astype(np.uint8)


def clean_image(gray):
    img = cv2.bilateralFilter(gray, C.BILATERAL_D, C.BILATERAL_SIGMA_COLOR, C.BILATERAL_SIGMA_SPACE)
    ink = sauvola_binarize(img)
    ink = morphology(ink)
    ink = deslant(deskew(ink))

    interp = cv2.INTER_AREA if max(ink.shape) > C.IMG_SIZE else cv2.INTER_LINEAR
    ink = cv2.resize(ink, (C.IMG_SIZE, C.IMG_SIZE), interpolation=interp)
    return min_max(ink)


def collect_images():
    lookup = {c.lower(): i for i, c in enumerate(C.CLASSES)}
    rows = []

    for p in C.DATA_ROOT.rglob("*"):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        label = next((lookup[part.lower()] for part in reversed(p.parts[:-1]) if part.lower() in lookup), None)
        if label is not None:
            rows.append({"orig_path": str(p), "label": label})

    df = pd.DataFrame(rows)
    if df.empty:
        raise FileNotFoundError(f"No class-labelled images found under {C.DATA_ROOT}")
    return df


def file_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def process_one(args):
    i, src, label = args
    gray = cv2.imread(src, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None

    dst = C.CACHE_DIR / C.CLASSES[label] / f"{i:07d}.png"
    cv2.imwrite(str(dst), clean_image(gray))
    return str(dst)


def build_cache():
    df = collect_images()
    print(f"Found {len(df)} images")

    if C.DEDUPLICATE:
        df["md5"] = [file_md5(p) for p in df["orig_path"]]
        df = df.drop_duplicates("md5").drop(columns="md5").reset_index(drop=True)
        print(f"After de-duplication: {len(df)} images")

    for c in C.CLASSES:
        (C.CACHE_DIR / c).mkdir(parents=True, exist_ok=True)

    jobs = list(zip(range(len(df)), df["orig_path"], df["label"]))
    with Pool(C.NUM_PREPROCESS_WORKERS) as pool:
        df["cached_path"] = list(pool.imap(process_one, jobs, chunksize=256))

    df = df.dropna(subset=["cached_path"]).reset_index(drop=True)
    df["class_name"] = df["label"].map(lambda l: C.CLASSES[l])
    df.to_csv(INDEX_FILE, index=False)

    print(df["class_name"].value_counts().to_string())
    print(f"Index written to {INDEX_FILE}")


def load_index():
    return pd.read_csv(INDEX_FILE)


def make_holdout_split(df, test_size):

    train_full, test = train_test_split(df, test_size=test_size, stratify=df["label"], random_state=C.SEED)
    train, val = train_test_split(train_full, test_size=C.VAL_SIZE, stratify=train_full["label"], random_state=C.SEED)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def kfold_splits(df):
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)

    for fold, (tr_idx, te_idx) in enumerate(skf.split(df, df["label"]), start=1):
        train_full, test = df.iloc[tr_idx], df.iloc[te_idx]
        train, val = train_test_split(train_full, test_size=C.VAL_SIZE, stratify=train_full["label"], random_state=C.SEED)
        yield fold, train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


class HandwritingDataset(Dataset):
    def __init__(self, df, augment=False):
        self.paths = df["cached_path"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.aug = T.RandomAffine(degrees=5, translate=(0.05, 0.05), scale=(0.95, 1.05)) if augment else None

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.imread(self.paths[i], cv2.IMREAD_GRAYSCALE)
        x = torch.from_numpy(img).float().div(255).unsqueeze(0)

        if self.aug is not None:
            x = self.aug(x)

        x = x.repeat(3, 1, 1)
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return x, self.labels[i]


def make_loader(df, shuffle, augment=False):
    return DataLoader(
        HandwritingDataset(df, augment=augment),
        batch_size=C.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=C.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=C.NUM_WORKERS > 0,
    )


if __name__ == "__main__":
    build_cache()
