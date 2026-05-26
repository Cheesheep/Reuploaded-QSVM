# src/preprocessing/dataset7_preprocess.py

"""
Preprocessing pipeline for Dataset7 breast ultrasound classification.

This script performs patient-level preprocessing for binary benign/malignant
classification using the Dataset7 breast ultrasound image dataset.

Pipeline:
    1. Read Excel labels.
    2. Scan Breast_images folder.
    3. Parse patient_id from image filename.
    4. Match each image to patient-level benign/malignant label.
    5. Extract image-level CNN features using pretrained ResNet18.
    6. Aggregate image-level features into patient-level features by mean pooling.
    7. Split patients into train/val/test sets.
    8. Fit StandardScaler and PCA on training patients only.
    9. Save train.npz, val.npz, test.npz for QSVM/RBF-SVM.

Expected raw data structure:
    data/raw/dataset7_breast_ultrasound/
    ├── Breast_images/
    │   ├── L2-0001-C001.png
    │   ├── L2-0001-C002.jpg
    │   └── ...
    ├── Breast_mask/
    │   └── ...
    └── labels.xlsx

Expected output:
    data/processed/dataset7/cnn_pca8_patient/
    ├── train.npz
    ├── val.npz
    ├── test.npz
    ├── patient_metadata.csv
    ├── image_metadata.csv
    ├── split_info.json
    ├── scaler.joblib
    └── pca.joblib
"""

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import joblib
import numpy as np
import pandas as pd

from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from torchvision import models, transforms

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import (
    PROJECT_ROOT,
    DATASET7_IMAGE_DIR,
    resolve_dataset7_label_xlsx,
    DATASET7_PROC_DIR,
)

# ============================================================
# Config
# ============================================================
@dataclass
class Dataset7PreprocessConfig:
    image_dir: str = str(DATASET7_IMAGE_DIR)
    label_xlsx: str = str(resolve_dataset7_label_xlsx())
    output_dir: str = str(DATASET7_PROC_DIR)

    seed: int = 42

    image_size: int = 224
    batch_size: int = 64
    num_workers: int = 4

    pretrained: bool = True
    cnn_model: str = "resnet18"

    pca_dim: int = 8

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15

    # 如果你的机器显存或时间有限，可以先设置一个较小值调试，例如 20。
    # 默认 None 表示使用每个患者的全部图像。
    max_images_per_patient: Optional[int] = None

    # 是否保存 512 维患者级 CNN 特征，方便后续复用。
    save_raw_patient_features: bool = True

    # 是否强制覆盖已有输出
    overwrite: bool = True

# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 对特征提取来说，确定性要求不是很强，但设置后更利于复现
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

# ============================================================
# Patient ID Parsing
# ============================================================
def canonicalize_patient_id(patient_id: str) -> str:
    """
    Convert patient IDs to a canonical form.

    Examples:
        L2-0003 -> L2-0003
        L3-300  -> L3-0300
        L3-0300 -> L3-0300

    This is useful because the Excel table may contain inconsistent padding,
    e.g., L3-300 instead of L3-0300.
    """
    patient_id = str(patient_id).strip()

    m = re.match(r"^(L\d+)-0*(\d+)$", patient_id)
    if m is None:
        return patient_id

    level = m.group(1)
    number = int(m.group(2))

    return f"{level}-{number:04d}"

def parse_patient_id_from_filename(filename: str) -> Optional[str]:
    """
    Parse patient ID from image filename.

    Expected examples:
        L2-0003-C019.png -> L2-0003
        L4-0025-C012.jpg -> L4-0025
        L3-300-C001.png  -> L3-0300

    Returns:
        canonical patient_id, or None if parsing fails.
    """
    stem = Path(filename).stem

    # Match strings such as:
    # L2-0003-C019
    # L3-300-C001
    # L4-0025-C12
    m = re.match(r"^(L\d+)-(\d+)-C\d+", stem, flags=re.IGNORECASE)

    if m is None:
        return None

    level = m.group(1).upper()
    number = int(m.group(2))

    return f"{level}-{number:04d}"

# ============================================================
# Excel Label Loading
# ============================================================
def load_excel_labels(label_xlsx: Path) -> pd.DataFrame:
    """
    Load patient-level labels from Excel.

    Expected columns include:
        序号
        部位
        级别
        良恶性（恶性1）
        是（1）否（0）转移

    Important:
        良恶性（恶性1）:
            0 = benign
            1 = malignant

    Returns:
        DataFrame with columns:
            patient_id
            level
            label
            metastasis
    """
    if not label_xlsx.exists():
        raise FileNotFoundError(f"Excel 标签文件不存在: {label_xlsx}")

    df = pd.read_excel(label_xlsx)

    # 去除全空列
    df = df.dropna(axis=1, how="all")

    # 尽量鲁棒地定位列名
    columns = list(df.columns)

    patient_col = None
    label_col = None
    level_col = None
    metastasis_col = None

    for c in columns:
        c_str = str(c).strip()

        if c_str == "序号":
            patient_col = c

        if "良恶性" in c_str:
            label_col = c

        if c_str == "级别":
            level_col = c

        if "转移" in c_str:
            metastasis_col = c

    if patient_col is None:
        raise ValueError(f"未在 Excel 中找到患者编号列，例如 '序号'。当前列名: {columns}")

    if label_col is None:
        raise ValueError(f"未在 Excel 中找到良恶性标签列，例如 '良恶性（恶性1）'。当前列名: {columns}")

    if level_col is None:
        raise ValueError(f"未在 Excel 中找到级别列，例如 '级别'。当前列名: {columns}")

    out = pd.DataFrame()
    out["patient_id_raw"] = df[patient_col].astype(str).str.strip()
    out["patient_id"] = out["patient_id_raw"].apply(canonicalize_patient_id)

    out["level"] = pd.to_numeric(df[level_col], errors="coerce")
    out["label"] = pd.to_numeric(df[label_col], errors="coerce")

    if metastasis_col is not None:
        out["metastasis"] = pd.to_numeric(df[metastasis_col], errors="coerce")
    else:
        out["metastasis"] = np.nan

    # 只保留 patient_id 和 label 有效的行
    out = out.dropna(subset=["patient_id", "label"])

    out["label"] = out["label"].astype(int)

    # 检查标签是否合法
    bad_labels = sorted(set(out["label"].unique()) - {0, 1})
    if len(bad_labels) > 0:
        raise ValueError(f"发现非法良恶性标签: {bad_labels}。期望 0=良性, 1=恶性。")

    # 如果同一 patient_id 在 Excel 中重复，检查标签是否一致
    dup = out[out.duplicated("patient_id", keep=False)]
    if len(dup) > 0:
        inconsistent = (
            dup.groupby("patient_id")["label"]
            .nunique()
            .reset_index()
        )
        inconsistent = inconsistent[inconsistent["label"] > 1]
        if len(inconsistent) > 0:
            raise ValueError(
                "Excel 中存在同一 patient_id 对应多个不同良恶性标签，请检查:\n"
                f"{inconsistent}"
            )

        # 标签一致则去重
        out = out.drop_duplicates("patient_id", keep="first")

    out = out.sort_values("patient_id").reset_index(drop=True)

    print("[INFO] Excel labels loaded.")
    print(f"[INFO] Number of labeled patients: {len(out)}")
    print("[INFO] Patient-level label distribution from Excel:")
    print(out["label"].value_counts().sort_index().rename(index={0: "benign(0)", 1: "malignant(1)"}))

    return out

# ============================================================
# Image Scanning and Metadata Construction
# ============================================================
def scan_image_files(image_dir: Path) -> List[Path]:
    """
    Scan png/jpg/jpeg images.
    """
    if not image_dir.exists():
        raise FileNotFoundError(f"图像文件夹不存在: {image_dir}")

    exts = {".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"}

    image_paths = [
        p for p in image_dir.rglob("*")
        if p.is_file() and p.suffix in exts
    ]

    image_paths = sorted(image_paths)

    if len(image_paths) == 0:
        raise RuntimeError(f"未在 {image_dir} 中找到 png/jpg/jpeg 图像。")

    print(f"[INFO] Found image files: {len(image_paths)}")

    return image_paths

def build_image_metadata(
    image_paths: List[Path],
    label_df: pd.DataFrame,
    max_images_per_patient: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Build image-level metadata table.

    Returns:
        image_metadata DataFrame with columns:
            image_path
            filename
            patient_id
            label
            level
            metastasis
    """
    label_map = {
        row["patient_id"]: {
            "label": int(row["label"]),
            "level": row["level"],
            "metastasis": row["metastasis"],
        }
        for _, row in label_df.iterrows()
    }

    records = []
    failed_parse = []
    unmatched = []

    for p in image_paths:
        pid = parse_patient_id_from_filename(p.name)

        if pid is None:
            failed_parse.append(str(p))
            continue

        if pid not in label_map:
            unmatched.append((str(p), pid))
            continue

        item = label_map[pid]

        records.append({
            "image_path": str(p),
            "filename": p.name,
            "patient_id": pid,
            "label": int(item["label"]),
            "level": item["level"],
            "metastasis": item["metastasis"],
        })

    if len(failed_parse) > 0:
        print(f"[WARNING] Failed to parse patient_id for {len(failed_parse)} images.")
        print("[WARNING] First 5 failed examples:")
        for x in failed_parse[:5]:
            print(f"  {x}")

    if len(unmatched) > 0:
        print(f"[WARNING] Images unmatched to Excel labels: {len(unmatched)}")
        print("[WARNING] First 5 unmatched examples:")
        for x, pid in unmatched[:5]:
            print(f"  image={x}, parsed_patient_id={pid}")

    meta = pd.DataFrame(records)

    if len(meta) == 0:
        raise RuntimeError("没有任何图像成功匹配到 Excel 标签，请检查命名规则和 Excel patient_id。")

    # 可选：每个患者最多取固定数量图像，用于快速调试或控制计算量
    if max_images_per_patient is not None:
        rng = np.random.default_rng(seed)
        sampled_records = []

        for pid, g in meta.groupby("patient_id"):
            if len(g) <= max_images_per_patient:
                sampled_records.append(g)
            else:
                idx = rng.choice(g.index.to_numpy(), size=max_images_per_patient, replace=False)
                sampled_records.append(g.loc[idx])

        meta = pd.concat(sampled_records, axis=0).sort_values(["patient_id", "filename"]).reset_index(drop=True)

        print(f"[INFO] Applied max_images_per_patient={max_images_per_patient}")
        print(f"[INFO] Images after sampling: {len(meta)}")

    print("[INFO] Image metadata constructed.")
    print(f"[INFO] Matched images: {len(meta)}")
    print(f"[INFO] Matched patients: {meta['patient_id'].nunique()}")

    print("[INFO] Image-level label distribution:")
    print(meta["label"].value_counts().sort_index().rename(index={0: "benign(0)", 1: "malignant(1)"}))

    print("[INFO] Patient-level label distribution after matching images:")
    patient_label = meta.drop_duplicates("patient_id")[["patient_id", "label"]]
    print(patient_label["label"].value_counts().sort_index().rename(index={0: "benign(0)", 1: "malignant(1)"}))

    return meta

# ============================================================
# Torch Dataset and Feature Extractor
# ============================================================
class UltrasoundImageDataset(Dataset):
    def __init__(self, image_metadata: pd.DataFrame, transform=None):
        self.meta = image_metadata.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, idx):
        row = self.meta.iloc[idx]
        image_path = row["image_path"]

        try:
            img = Image.open(image_path).convert("RGB")
        except Exception as e:
            raise RuntimeError(f"读取图像失败: {image_path}, error={e}")

        if self.transform is not None:
            img = self.transform(img)

        return {
            "image": img,
            "patient_id": row["patient_id"],
            "label": int(row["label"]),
            "image_path": image_path,
        }

def build_transform(image_size: int):
    """
    ImageNet-style preprocessing for pretrained CNN.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

def build_resnet18_feature_extractor(pretrained: bool = True) -> nn.Module:
    """
    Build ResNet18 feature extractor.

    Output dimension:
        512
    """
    try:
        # torchvision >= 0.13
        if pretrained:
            weights = models.ResNet18_Weights.IMAGENET1K_V1
        else:
            weights = None

        model = models.resnet18(weights=weights)

    except Exception:
        # older torchvision
        model = models.resnet18(pretrained=pretrained)

    # Remove final fully connected layer.
    # Original ResNet18:
    #   conv -> bn -> relu -> maxpool -> layers -> avgpool -> fc
    # We keep everything before fc.
    feature_extractor = nn.Sequential(*list(model.children())[:-1])

    return feature_extractor

@torch.no_grad()
def extract_image_features(
    image_metadata: pd.DataFrame,
    batch_size: int,
    num_workers: int,
    image_size: int,
    pretrained: bool,
    device: torch.device,
) -> Tuple[np.ndarray, List[str], np.ndarray, List[str]]:
    """
    Extract image-level CNN features.

    Returns:
        features: [num_images, 512]
        patient_ids: list of patient_id for each image
        labels: [num_images]
        image_paths: list of image paths
    """
    transform = build_transform(image_size)

    dataset = UltrasoundImageDataset(image_metadata, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if device.type == "cuda" else False,
    )

    model = build_resnet18_feature_extractor(pretrained=pretrained)
    model = model.to(device)
    model.eval()

    all_features = []
    all_patient_ids = []
    all_labels = []
    all_image_paths = []

    t0 = time.time()

    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)

        feats = model(images)              # [B, 512, 1, 1]
        feats = feats.flatten(start_dim=1) # [B, 512]

        all_features.append(feats.cpu().numpy())

        all_patient_ids.extend(list(batch["patient_id"]))
        all_labels.extend(batch["label"].cpu().numpy().astype(int).tolist())
        all_image_paths.extend(list(batch["image_path"]))

        if (batch_idx + 1) % 20 == 0:
            done = min((batch_idx + 1) * batch_size, len(dataset))
            print(f"[INFO] Extracted features: {done}/{len(dataset)} images")

    features = np.concatenate(all_features, axis=0).astype(np.float32)
    labels = np.asarray(all_labels, dtype=np.int64)

    elapsed = time.time() - t0

    print(f"[INFO] CNN feature extraction finished.")
    print(f"[INFO] Image-level feature shape: {features.shape}")
    print(f"[INFO] Feature extraction time: {elapsed:.2f} sec")

    return features, all_patient_ids, labels, all_image_paths

# ============================================================
# Patient Feature Aggregation
# ============================================================
def aggregate_patient_features(
    image_features: np.ndarray,
    patient_ids: List[str],
    labels: np.ndarray,
    image_paths: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Aggregate image-level CNN features into patient-level features.

    Strategy:
        For each patient, compute the mean of all image-level CNN features.

    Args:
        image_features:
            [num_images, feature_dim], e.g. [41689, 512]
        patient_ids:
            patient_id for each image
        labels:
            image-level labels inherited from patient labels
        image_paths:
            image path for each image

    Returns:
        patient_features:
            [num_patients, feature_dim]
        patient_labels:
            [num_patients]
        unique_patient_ids:
            [num_patients]
        patient_metadata:
            DataFrame containing patient_id, label, num_images
    """
    if len(image_features) != len(patient_ids):
        raise ValueError("image_features 和 patient_ids 数量不一致。")

    if len(labels) != len(patient_ids):
        raise ValueError("labels 和 patient_ids 数量不一致。")

    patient_to_indices = defaultdict(list)

    for idx, pid in enumerate(patient_ids):
        patient_to_indices[pid].append(idx)

    unique_patient_ids = sorted(patient_to_indices.keys())

    patient_features = []
    patient_labels = []
    patient_records = []

    for pid in unique_patient_ids:
        idxs = patient_to_indices[pid]

        feats = image_features[idxs]
        labs = labels[idxs]

        # 同一患者的所有图像应该具有相同 label
        if len(set(labs.tolist())) != 1:
            raise ValueError(f"患者 {pid} 的图像标签不一致，请检查 Excel 或文件名匹配。")

        patient_feat = feats.mean(axis=0)
        patient_label = int(labs[0])

        patient_features.append(patient_feat)
        patient_labels.append(patient_label)

        patient_records.append({
            "patient_id": pid,
            "label": patient_label,
            "num_images": len(idxs),
            "first_image_path": image_paths[idxs[0]],
        })

    patient_features = np.stack(patient_features, axis=0).astype(np.float32)
    patient_labels = np.asarray(patient_labels, dtype=np.int64)
    unique_patient_ids = np.asarray(unique_patient_ids)

    patient_metadata = pd.DataFrame(patient_records)

    print("[INFO] Patient-level feature aggregation finished.")
    print(f"[INFO] Patient-level feature shape: {patient_features.shape}")
    print(f"[INFO] Number of patients: {len(unique_patient_ids)}")

    print("[INFO] Patient-level label distribution:")
    print(pd.Series(patient_labels).value_counts().sort_index().rename(index={0: "benign(0)", 1: "malignant(1)"}))

    print("[INFO] Number of images per patient:")
    print(patient_metadata["num_images"].describe())

    return patient_features, patient_labels, unique_patient_ids, patient_metadata

# ============================================================
# Patient-level Train / Val / Test Split
# ============================================================
def split_patient_level_data(
    X: np.ndarray,
    y: np.ndarray,
    patient_ids: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
):
    """
    Split patient-level data into train/val/test sets.

    Important:
        This split is performed at patient level, not image level,
        to avoid data leakage.

    Recommended:
        train_ratio=0.70
        val_ratio=0.15
        test_ratio=0.15
    """
    ratio_sum = train_ratio + val_ratio + test_ratio

    if not np.isclose(ratio_sum, 1.0):
        raise ValueError(
            f"train_ratio + val_ratio + test_ratio 必须等于 1，当前为 {ratio_sum}"
        )

    indices = np.arange(len(y))

    # 第一次划分：train vs temp
    temp_ratio = val_ratio + test_ratio

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=temp_ratio,
        random_state=seed,
        stratify=y,
    )

    # 第二次划分：val vs test
    y_temp = y[temp_idx]

    relative_test_ratio = test_ratio / temp_ratio

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=y_temp,
    )

    split = {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx,
    }

    print("[INFO] Patient-level split finished.")
    for split_name, idx in split.items():
        yy = y[idx]
        print(f"[INFO] {split_name}: {len(idx)} patients")
        print(pd.Series(yy).value_counts().sort_index().rename(index={0: "benign(0)", 1: "malignant(1)"}))

    return (
        X[train_idx],
        y[train_idx],
        patient_ids[train_idx],
        X[val_idx],
        y[val_idx],
        patient_ids[val_idx],
        X[test_idx],
        y[test_idx],
        patient_ids[test_idx],
        split,
    )

# ============================================================
# Standardization and PCA
# ============================================================
def standardize_and_pca(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    pca_dim: int,
):
    """
    Fit StandardScaler and PCA only on training set.

    This is important to avoid data leakage.

    Args:
        X_train, X_val, X_test:
            Patient-level CNN features, usually 512-dimensional.
        pca_dim:
            Target PCA dimension, e.g. 8.

    Returns:
        X_train_pca, X_val_pca, X_test_pca, scaler, pca
    """
    if X_train.shape[0] < pca_dim:
        raise ValueError(
            f"训练样本数 {X_train.shape[0]} 小于 PCA 维度 {pca_dim}，无法进行 PCA。"
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    pca = PCA(n_components=pca_dim, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_val_pca = pca.transform(X_val_scaled)
    X_test_pca = pca.transform(X_test_scaled)

    X_train_pca = X_train_pca.astype(np.float32)
    X_val_pca = X_val_pca.astype(np.float32)
    X_test_pca = X_test_pca.astype(np.float32)

    print("[INFO] Standardization and PCA finished.")
    print(f"[INFO] PCA target dimension: {pca_dim}")
    print(f"[INFO] X_train_pca shape: {X_train_pca.shape}")
    print(f"[INFO] X_val_pca shape  : {X_val_pca.shape}")
    print(f"[INFO] X_test_pca shape : {X_test_pca.shape}")
    print(f"[INFO] PCA explained variance ratio sum: {pca.explained_variance_ratio_.sum():.4f}")
    print(f"[INFO] PCA explained variance ratio: {pca.explained_variance_ratio_}")

    return X_train_pca, X_val_pca, X_test_pca, scaler, pca

# ============================================================
# Save Outputs
# ============================================================
def save_outputs(
    output_dir: Path,
    cfg: Dataset7PreprocessConfig,
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_patient_ids: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    val_patient_ids: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_patient_ids: np.ndarray,
    image_metadata: pd.DataFrame,
    patient_metadata: pd.DataFrame,
    split_indices: Dict[str, np.ndarray],
    scaler: StandardScaler,
    pca: PCA,
    raw_patient_features: Optional[np.ndarray] = None,
    raw_patient_labels: Optional[np.ndarray] = None,
    raw_patient_ids: Optional[np.ndarray] = None,
):
    """
    Save preprocessed train/val/test sets and metadata.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.npz"
    val_path = output_dir / "val.npz"
    test_path = output_dir / "test.npz"

    np.savez(
        train_path,
        X=X_train,
        y=y_train,
        patient_ids=train_patient_ids,
    )

    np.savez(
        val_path,
        X=X_val,
        y=y_val,
        patient_ids=val_patient_ids,
    )

    np.savez(
        test_path,
        X=X_test,
        y=y_test,
        patient_ids=test_patient_ids,
    )

    image_metadata_path = output_dir / "image_metadata.csv"
    patient_metadata_path = output_dir / "patient_metadata.csv"

    image_metadata.to_csv(image_metadata_path, index=False, encoding="utf-8-sig")
    patient_metadata.to_csv(patient_metadata_path, index=False, encoding="utf-8-sig")

    scaler_path = output_dir / "scaler.joblib"
    pca_path = output_dir / "pca.joblib"

    joblib.dump(scaler, scaler_path)
    joblib.dump(pca, pca_path)

    split_info = {
        "config": asdict(cfg),
        "label_definition": {
            "0": "benign",
            "1": "malignant",
        },
        "feature_pipeline": {
            "image_feature_extractor": cfg.cnn_model,
            "pretrained": cfg.pretrained,
            "image_size": cfg.image_size,
            "image_level_feature_dim": int(raw_patient_features.shape[1]) if raw_patient_features is not None else None,
            "patient_aggregation": "mean_pooling_over_images",
            "scaler": "StandardScaler fitted on training patients only",
            "pca_dim": cfg.pca_dim,
            "pca_fitted_on": "training patients only",
        },
        "split_strategy": {
            "level": "patient-level",
            "train_ratio": cfg.train_ratio,
            "val_ratio": cfg.val_ratio,
            "test_ratio": cfg.test_ratio,
            "seed": cfg.seed,
        },
        "num_samples": {
            "train_patients": int(len(y_train)),
            "val_patients": int(len(y_val)),
            "test_patients": int(len(y_test)),
            "total_patients": int(len(y_train) + len(y_val) + len(y_test)),
        },
        "class_distribution": {
            "train": {
                "benign_0": int(np.sum(y_train == 0)),
                "malignant_1": int(np.sum(y_train == 1)),
            },
            "val": {
                "benign_0": int(np.sum(y_val == 0)),
                "malignant_1": int(np.sum(y_val == 1)),
            },
            "test": {
                "benign_0": int(np.sum(y_test == 0)),
                "malignant_1": int(np.sum(y_test == 1)),
            },
        },
        "pca": {
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "explained_variance_ratio_sum": float(pca.explained_variance_ratio_.sum()),
        },
        "files": {
            "train_npz": str(train_path),
            "val_npz": str(val_path),
            "test_npz": str(test_path),
            "image_metadata_csv": str(image_metadata_path),
            "patient_metadata_csv": str(patient_metadata_path),
            "scaler_joblib": str(scaler_path),
            "pca_joblib": str(pca_path),
        }
    }

    split_info_path = output_dir / "split_info.json"

    with open(split_info_path, "w", encoding="utf-8") as f:
        json.dump(split_info, f, ensure_ascii=False, indent=2)

    if raw_patient_features is not None and raw_patient_labels is not None and raw_patient_ids is not None:
        raw_feature_path = output_dir / "patient_cnn512_features.npz"
        np.savez(
            raw_feature_path,
            X=raw_patient_features,
            y=raw_patient_labels,
            patient_ids=raw_patient_ids,
        )
        split_info["files"]["patient_cnn512_features_npz"] = str(raw_feature_path)

        # 重新写一次 split_info，补充 raw feature 文件路径
        with open(split_info_path, "w", encoding="utf-8") as f:
            json.dump(split_info, f, ensure_ascii=False, indent=2)

    print("\n[INFO] Saved preprocessed Dataset7 files:")
    print(f"  train.npz              : {train_path}")
    print(f"  val.npz                : {val_path}")
    print(f"  test.npz               : {test_path}")
    print(f"  image_metadata.csv     : {image_metadata_path}")
    print(f"  patient_metadata.csv   : {patient_metadata_path}")
    print(f"  scaler.joblib          : {scaler_path}")
    print(f"  pca.joblib             : {pca_path}")
    print(f"  split_info.json        : {split_info_path}")

    if raw_patient_features is not None:
        print(f"  patient_cnn512_features: {output_dir / 'patient_cnn512_features.npz'}")

# ============================================================
# Main Pipeline
# ============================================================
def run_preprocessing(cfg: Dataset7PreprocessConfig):
    """
    Complete preprocessing pipeline.
    """
    set_seed(cfg.seed)

    image_dir = Path(cfg.image_dir)
    label_xlsx = Path(cfg.label_xlsx)
    output_dir = Path(cfg.output_dir)

    print("=" * 80)
    print("[INFO] Dataset7 Breast Ultrasound Preprocessing")
    print("=" * 80)
    print(f"[INFO] Project root : {PROJECT_ROOT}")
    print(f"[INFO] Image dir    : {image_dir}")
    print(f"[INFO] Label xlsx   : {label_xlsx}")
    print(f"[INFO] Output dir   : {output_dir}")
    print(f"[INFO] CNN model    : {cfg.cnn_model}")
    print(f"[INFO] Pretrained   : {cfg.pretrained}")
    print(f"[INFO] PCA dim      : {cfg.pca_dim}")
    print(f"[INFO] Seed         : {cfg.seed}")
    print("=" * 80)

    if output_dir.exists() and not cfg.overwrite:
        raise FileExistsError(
            f"输出目录已存在且 overwrite=False: {output_dir}"
        )

    if cfg.cnn_model.lower() != "resnet18":
        raise NotImplementedError(
            "当前版本只实现了 ResNet18 特征提取。"
            "如果后续要使用 ResNet50/EfficientNet，可以再扩展。"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # --------------------------------------------------------
    # 1. Load Excel labels
    # --------------------------------------------------------
    label_df = load_excel_labels(label_xlsx)

    # --------------------------------------------------------
    # 2. Scan images
    # --------------------------------------------------------
    image_paths = scan_image_files(image_dir)

    # --------------------------------------------------------
    # 3. Build image-level metadata
    # --------------------------------------------------------
    image_metadata = build_image_metadata(
        image_paths=image_paths,
        label_df=label_df,
        max_images_per_patient=cfg.max_images_per_patient,
        seed=cfg.seed,
    )

    # --------------------------------------------------------
    # 4. Extract image-level CNN features
    # --------------------------------------------------------
    image_features, image_patient_ids, image_labels, image_path_list = extract_image_features(
        image_metadata=image_metadata,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        image_size=cfg.image_size,
        pretrained=cfg.pretrained,
        device=device,
    )

    # --------------------------------------------------------
    # 5. Aggregate to patient-level features
    # --------------------------------------------------------
    patient_features, patient_labels, patient_ids, patient_metadata = aggregate_patient_features(
        image_features=image_features,
        patient_ids=image_patient_ids,
        labels=image_labels,
        image_paths=image_path_list,
    )

    # --------------------------------------------------------
    # 6. Patient-level train/val/test split
    # --------------------------------------------------------
    (
        X_train_raw,
        y_train,
        train_patient_ids,
        X_val_raw,
        y_val,
        val_patient_ids,
        X_test_raw,
        y_test,
        test_patient_ids,
        split_indices,
    ) = split_patient_level_data(
        X=patient_features,
        y=patient_labels,
        patient_ids=patient_ids,
        train_ratio=cfg.train_ratio,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
    )

    # --------------------------------------------------------
    # 7. StandardScaler + PCA
    # --------------------------------------------------------
    X_train_pca, X_val_pca, X_test_pca, scaler, pca = standardize_and_pca(
        X_train=X_train_raw,
        X_val=X_val_raw,
        X_test=X_test_raw,
        pca_dim=cfg.pca_dim,
    )

    # --------------------------------------------------------
    # 8. Save outputs
    # --------------------------------------------------------
    if cfg.save_raw_patient_features:
        raw_patient_features = patient_features
        raw_patient_labels = patient_labels
        raw_patient_ids = patient_ids
    else:
        raw_patient_features = None
        raw_patient_labels = None
        raw_patient_ids = None

    save_outputs(
        output_dir=output_dir,
        cfg=cfg,
        X_train=X_train_pca,
        y_train=y_train,
        train_patient_ids=train_patient_ids,
        X_val=X_val_pca,
        y_val=y_val,
        val_patient_ids=val_patient_ids,
        X_test=X_test_pca,
        y_test=y_test,
        test_patient_ids=test_patient_ids,
        image_metadata=image_metadata,
        patient_metadata=patient_metadata,
        split_indices=split_indices,
        scaler=scaler,
        pca=pca,
        raw_patient_features=raw_patient_features,
        raw_patient_labels=raw_patient_labels,
        raw_patient_ids=raw_patient_ids,
    )

    print("\n" + "=" * 80)
    print("[INFO] Dataset7 preprocessing completed successfully.")
    print("=" * 80)

# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="Preprocess Dataset7 breast ultrasound data for patient-level QSVM classification."
    )

    parser.add_argument(
        "--image_dir",
        type=str,
        default=str(DATASET7_IMAGE_DIR),
        help="Directory containing Breast_images.",
    )

    parser.add_argument(
        "--label_xlsx",
        type=str,
        default=str(resolve_dataset7_label_xlsx()),
        help="Excel file containing patient-level labels.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(DATASET7_PROC_DIR),
        help="Output directory for processed train/val/test npz files.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Input image size for CNN feature extractor.",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for CNN feature extraction.",
    )

    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of DataLoader workers.",
    )

    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Use ResNet18 without ImageNet pretrained weights.",
    )

    parser.add_argument(
        "--pca_dim",
        type=int,
        default=8,
        help="Target PCA feature dimension for QSVM.",
    )

    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.70,
        help="Patient-level training ratio.",
    )

    parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.15,
        help="Patient-level validation ratio.",
    )

    parser.add_argument(
        "--test_ratio",
        type=float,
        default=0.15,
        help="Patient-level test ratio.",
    )

    parser.add_argument(
        "--max_images_per_patient",
        type=int,
        default=None,
        help=(
            "Maximum number of images sampled per patient. "
            "Use this for debugging or reducing computation. "
            "Default None means using all images."
        ),
    )

    parser.add_argument(
        "--no_save_raw_patient_features",
        action="store_true",
        help="Do not save 512-dimensional patient-level CNN features.",
    )

    parser.add_argument(
        "--no_overwrite",
        action="store_true",
        help="Do not overwrite if output directory already exists.",
    )

    args = parser.parse_args()

    cfg = Dataset7PreprocessConfig(
        image_dir=args.image_dir,
        label_xlsx=args.label_xlsx,
        output_dir=args.output_dir,
        seed=args.seed,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        cnn_model="resnet18",
        pca_dim=args.pca_dim,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        max_images_per_patient=args.max_images_per_patient,
        save_raw_patient_features=not args.no_save_raw_patient_features,
        overwrite=not args.no_overwrite,
    )

    run_preprocessing(cfg)

if __name__ == "__main__":
    main()
