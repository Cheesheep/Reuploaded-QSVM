# src/preprocessing/ct_preprocess.py
import cv2
import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path
from sklearn.model_selection import train_test_split

from src.common.paths import CT_RAW_DIR, CT_SPLIT_DIR, CT_TENSOR_DIR, ensure_dirs

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

@dataclass
class CTConfig:
    seed: int = 42
    image_size: int = 224
    test_size: float = 0.2
    val_size: float = 0.2    # overall val ratio
    use_clahe: bool = False

def _collect_image_paths(root: Path):
    rows = []
    # 目录结构: ct/benign/*.png, ct/malignant/*.png
    class_map = {"benign": 0, "malignant": 1}
    for cls_name, label in class_map.items():
        cls_dir = root / cls_name
        if not cls_dir.exists():
            continue
        for p in cls_dir.rglob("*"):
            if p.suffix.lower() in IMG_EXTS:
                rows.append({"path": str(p), "label": label, "class_name": cls_name})
    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise RuntimeError(f"No images found under: {root}")
    return df

def _preprocess_one_image(path: str, image_size: int, use_clahe: bool):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")

    # resize
    img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)

    # optional CLAHE
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)

    # robust intensity normalization: [p1,p99] -> [0,1]
    p1, p99 = np.percentile(img, 1), np.percentile(img, 99)
    img = np.clip(img, p1, p99)
    img = (img - p1) / (p99 - p1 + 1e-8)

    return img.astype(np.float32)  # shape (H,W), range [0,1]

def _build_tensor(df: pd.DataFrame, cfg: CTConfig):
    images, labels = [], []
    for _, r in df.iterrows():
        img = _preprocess_one_image(r["path"], cfg.image_size, cfg.use_clahe)
        images.append(img)
        labels.append(int(r["label"]))
    X = np.stack(images, axis=0)          # [N,H,W]
    y = np.array(labels, dtype=np.int64)  # [N]
    return X, y

def preprocess_ct(cfg: CTConfig):
    ensure_dirs()

    df = _collect_image_paths(CT_RAW_DIR)

    # split: train_val / test
    df_train_val, df_test = train_test_split(
        df, test_size=cfg.test_size, random_state=cfg.seed, stratify=df["label"]
    )
    # split: train / val
    val_ratio_in_train_val = cfg.val_size / (1.0 - cfg.test_size)
    df_train, df_val = train_test_split(
        df_train_val, test_size=val_ratio_in_train_val,
        random_state=cfg.seed, stratify=df_train_val["label"]
    )

    # save csv splits
    CT_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    df_train.to_csv(CT_SPLIT_DIR / "train.csv", index=False)
    df_val.to_csv(CT_SPLIT_DIR / "val.csv", index=False)
    df_test.to_csv(CT_SPLIT_DIR / "test.csv", index=False)

    # build tensors and save
    X_train, y_train = _build_tensor(df_train, cfg)
    X_val, y_val = _build_tensor(df_val, cfg)
    X_test, y_test = _build_tensor(df_test, cfg)

    CT_TENSOR_DIR.mkdir(parents=True, exist_ok=True)
    np.save(CT_TENSOR_DIR / "train_images.npy", X_train)
    np.save(CT_TENSOR_DIR / "train_labels.npy", y_train)
    np.save(CT_TENSOR_DIR / "val_images.npy", X_val)
    np.save(CT_TENSOR_DIR / "val_labels.npy", y_val)
    np.save(CT_TENSOR_DIR / "test_images.npy", X_test)
    np.save(CT_TENSOR_DIR / "test_labels.npy", y_test)

    print("[CT] Done.")
    print(f"[CT] Train/Val/Test: {len(df_train)}/{len(df_val)}/{len(df_test)}")
    print(f"[CT] Saved splits to: {CT_SPLIT_DIR}")
    print(f"[CT] Saved tensors to: {CT_TENSOR_DIR}")