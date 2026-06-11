import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.common.paths import PROJECT_ROOT


@dataclass
class PreprocessingArtifacts:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    scaler_std: StandardScaler
    pca: PCA
    scaler_mm: MinMaxScaler


def canonicalize_patient_id(patient_id: str) -> str:
    patient_id = str(patient_id).strip()
    parts = patient_id.split("-", maxsplit=1)
    if len(parts) != 2 or not parts[1].isdigit():
        return patient_id
    return f"{parts[0].upper()}-{int(parts[1]):04d}"


def parse_levels(levels_text: str) -> List[int]:
    levels = []
    for token in str(levels_text).split(","):
        token = token.strip()
        if token:
            levels.append(int(token))

    if len(levels) != 3:
        raise ValueError(f"--levels expects exactly 3 classes, got {levels}.")
    if len(set(levels)) != 3:
        raise ValueError(f"--levels contains duplicates: {levels}.")
    return levels


def validate_split_ratio(train_ratio: float, val_ratio: float, test_ratio: float):
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError(
            f"train_ratio + val_ratio + test_ratio must equal 1.0, got {total:.6f}."
        )


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def print_class_distribution(name: str, y: np.ndarray, label_names: Dict[int, str]):
    unique, counts = np.unique(y, return_counts=True)
    print(f"[INFO] {name} class distribution:")
    print(f"  total : {len(y)}")
    for label, count in zip(unique.tolist(), counts.tolist()):
        print(f"  {label_names[int(label)]}: {count}")


def infer_dataset7_label_columns(df: pd.DataFrame) -> Tuple[str, str]:
    patient_col = None
    level_col = None

    for col in df.columns:
        col_text = str(col).strip()
        if col_text == "序号":
            patient_col = col
        if col_text == "级别":
            level_col = col

    if patient_col is None:
        raise ValueError(f"Could not find patient id column '序号'. Columns: {list(df.columns)}")
    if level_col is None:
        raise ValueError(f"Could not find level column '级别'. Columns: {list(df.columns)}")

    return patient_col, level_col


def load_level_mapping(label_xlsx: Path, target_levels: Sequence[int]) -> Dict[str, int]:
    if not label_xlsx.exists():
        raise FileNotFoundError(f"Label Excel file not found: {label_xlsx}")

    df = pd.read_excel(label_xlsx).dropna(axis=1, how="all")
    patient_col, level_col = infer_dataset7_label_columns(df)

    out = pd.DataFrame(
        {
            "patient_id": df[patient_col].astype(str).map(canonicalize_patient_id),
            "level": pd.to_numeric(df[level_col], errors="coerce"),
        }
    )
    out = out.dropna(subset=["patient_id", "level"]).copy()
    out["level"] = out["level"].astype(int)
    out = out[out["level"].isin(target_levels)].drop_duplicates("patient_id", keep="first")

    if out.empty:
        raise RuntimeError(
            f"No patient labels matched target levels {list(target_levels)} in {label_xlsx}."
        )

    return dict(zip(out["patient_id"], out["level"]))


def load_patient_feature_dataset(
    feature_npz: Path,
    level_map: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not feature_npz.exists():
        raise FileNotFoundError(f"Feature NPZ file not found: {feature_npz}")

    npz_obj = np.load(feature_npz, allow_pickle=True)
    for key in ["X", "patient_ids"]:
        if key not in npz_obj:
            raise KeyError(
                f"{feature_npz} is missing key '{key}'. Available keys: {list(npz_obj.keys())}"
            )

    X = np.asarray(npz_obj["X"], dtype=np.float64)
    patient_ids = np.asarray(npz_obj["patient_ids"]).astype(str)
    patient_ids = np.array([canonicalize_patient_id(x) for x in patient_ids], dtype=object)

    keep_mask = np.array([pid in level_map for pid in patient_ids], dtype=bool)
    X = X[keep_mask]
    patient_ids = patient_ids[keep_mask]
    y = np.array([level_map[pid] for pid in patient_ids], dtype=np.int64)

    if len(X) == 0:
        raise RuntimeError("No patient features matched the requested multiclass labels.")

    return X, y, patient_ids


def split_patient_dataset(
    X: np.ndarray,
    y: np.ndarray,
    patient_ids: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
):
    validate_split_ratio(train_ratio, val_ratio, test_ratio)

    indices = np.arange(len(y))
    train_idx, temp_idx = train_test_split(
        indices,
        train_size=train_ratio,
        random_state=seed,
        stratify=y,
    )

    temp_ratio = val_ratio + test_ratio
    val_ratio_in_temp = val_ratio / temp_ratio
    val_idx, test_idx = train_test_split(
        temp_idx,
        train_size=val_ratio_in_temp,
        random_state=seed,
        stratify=y[temp_idx],
    )

    split = {"train": train_idx, "val": val_idx, "test": test_idx}

    return (
        (X[train_idx], y[train_idx], patient_ids[train_idx]),
        (X[val_idx], y[val_idx], patient_ids[val_idx]),
        (X[test_idx], y[test_idx], patient_ids[test_idx]),
        split,
    )


def fit_train_only_preprocessing(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    pca_dim: int,
    seed: int,
) -> PreprocessingArtifacts:
    scaler_std = StandardScaler()
    X_train_std = scaler_std.fit_transform(X_train)
    X_val_std = scaler_std.transform(X_val)
    X_test_std = scaler_std.transform(X_test)

    pca = PCA(n_components=pca_dim, random_state=seed)
    X_train_pca = pca.fit_transform(X_train_std)
    X_val_pca = pca.transform(X_val_std)
    X_test_pca = pca.transform(X_test_std)

    scaler_mm = MinMaxScaler(feature_range=(0.0, 1.0))
    X_train_mm = scaler_mm.fit_transform(X_train_pca)
    X_val_mm = scaler_mm.transform(X_val_pca)
    X_test_mm = scaler_mm.transform(X_test_pca)

    return PreprocessingArtifacts(
        X_train=X_train_mm,
        X_val=X_val_mm,
        X_test=X_test_mm,
        scaler_std=scaler_std,
        pca=pca,
        scaler_mm=scaler_mm,
    )


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Sequence[int],
) -> Dict[str, Any]:
    per_class_recall = recall_score(
        y_true,
        y_pred,
        labels=list(labels),
        average=None,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    support = [(y_true == label).sum() for label in labels]

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class_recall": {
            str(label): float(val) for label, val in zip(labels, per_class_recall.tolist())
        },
        "support_per_class": {str(label): int(val) for label, val in zip(labels, support)},
        "confusion_matrix": cm.tolist(),
    }


def save_split_predictions(
    run_dir: Path,
    split_name: str,
    patient_ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    class_labels: Sequence[int],
) -> Path:
    out_path = run_dir / f"{split_name}_predictions.npz"
    np.savez(
        out_path,
        patient_ids=np.asarray(patient_ids),
        y_true=np.asarray(y_true, dtype=np.int64),
        y_pred=np.asarray(y_pred, dtype=np.int64),
        y_proba=np.asarray(y_proba, dtype=np.float64),
        class_labels=np.asarray(class_labels, dtype=np.int64),
    )
    return out_path


def save_json(path: Path, payload: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def make_run_dir(
    results_dir: Path,
    run_name: str,
) -> Path:
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    run_dir = results_dir / f"{run_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def compute_kernel_diagnostics(K_train: np.ndarray) -> Dict[str, float]:
    diag = np.diag(K_train)
    symmetry_error = float(np.max(np.abs(K_train - K_train.T)))
    row_means = K_train.mean(axis=1)
    return {
        "symmetry_error_max_abs": symmetry_error,
        "diag_min": float(diag.min()),
        "diag_max": float(diag.max()),
        "diag_mean": float(diag.mean()),
        "matrix_min": float(K_train.min()),
        "matrix_max": float(K_train.max()),
        "matrix_mean": float(K_train.mean()),
        "row_mean_min": float(row_means.min()),
        "row_mean_max": float(row_means.max()),
    }


def summarize_multiclass_run(
    *,
    cfg_dict: Dict[str, Any],
    feature_npz: Path,
    label_xlsx: Path,
    levels: Sequence[int],
    label_names: Dict[int, str],
    y_all: np.ndarray,
    y_train: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
    raw_feature_dim: int,
    artifacts: PreprocessingArtifacts,
    split_indices: Dict[str, np.ndarray],
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    test_metrics: Dict[str, Any],
    artifacts_dict: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    summary = {
        "config": cfg_dict,
        "feature_npz": project_relative(feature_npz),
        "label_xlsx": project_relative(label_xlsx),
        "label_definition": {str(level): label_names[level] for level in levels},
        "num_patients": {
            "filtered_total": int(len(y_all)),
            "train": int(len(y_train)),
            "val": int(len(y_val)),
            "test": int(len(y_test)),
        },
        "class_distribution": {
            "filtered_total": {str(level): int((y_all == level).sum()) for level in levels},
            "train": {str(level): int((y_train == level).sum()) for level in levels},
            "val": {str(level): int((y_val == level).sum()) for level in levels},
            "test": {str(level): int((y_test == level).sum()) for level in levels},
        },
        "preprocessing": {
            "raw_feature_dim": int(raw_feature_dim),
            "pca_dim": int(artifacts.X_train.shape[1]),
            "pca_explained_variance_ratio_sum": float(
                np.sum(artifacts.pca.explained_variance_ratio_)
            ),
            "minmax_train_range": [
                float(artifacts.X_train.min()),
                float(artifacts.X_train.max()),
            ],
            "scaler": "StandardScaler fitted on training patients only",
            "pca": "PCA fitted on training patients only",
            "minmax": "MinMaxScaler([0,1]) fitted on training patients only",
        },
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "artifacts": artifacts_dict,
        "split_indices": {name: indices.tolist() for name, indices in split_indices.items()},
    }

    if extra:
        summary.update(extra)

    return summary
