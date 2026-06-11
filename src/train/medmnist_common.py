import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from src.common.paths import PROJECT_ROOT
from src.train.multiclass3_common import (
    PreprocessingArtifacts,
    compute_kernel_diagnostics,
    compute_multiclass_metrics,
    fit_train_only_preprocessing,
    make_run_dir,
    project_relative,
    save_json,
    save_split_predictions,
)


@dataclass
class SplitFeatures:
    X: np.ndarray
    y: np.ndarray
    sample_ids: np.ndarray


@dataclass
class MedMNISTFeatureDataset:
    dataset_name: str
    size: int
    resize_to: int
    label_map: Dict[int, str]
    official_counts: Dict[str, int]
    feature_extractor: str
    train: SplitFeatures
    val: SplitFeatures
    test: SplitFeatures


def load_dataset_info(data_dir: Path) -> Dict[str, Any]:
    info_path = data_dir / "dataset_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"dataset_info.json not found under {data_dir}")

    with open(info_path, "r", encoding="utf-8") as f:
        info = json.load(f)

    required = ["dataset_name", "size", "label_map", "official_counts", "feature_extractor"]
    missing = [key for key in required if key not in info]
    if missing:
        raise KeyError(f"{info_path} is missing keys: {missing}")
    return info


def parse_label_map(raw_label_map: Dict[str, str]) -> Dict[int, str]:
    return {int(key): str(value) for key, value in raw_label_map.items()}


def load_split_features(data_dir: Path, split_name: str) -> SplitFeatures:
    split_path = data_dir / f"{split_name}_features.npz"
    if not split_path.exists():
        raise FileNotFoundError(f"{split_name}_features.npz not found under {data_dir}")

    npz_obj = np.load(split_path, allow_pickle=True)
    required = ["X", "y", "sample_ids"]
    missing = [key for key in required if key not in npz_obj]
    if missing:
        raise KeyError(f"{split_path} is missing keys: {missing}")

    X = np.asarray(npz_obj["X"], dtype=np.float64)
    y = np.asarray(npz_obj["y"], dtype=np.int64).reshape(-1)
    sample_ids = np.asarray(npz_obj["sample_ids"]).astype(str)

    if not (len(X) == len(y) == len(sample_ids)):
        raise ValueError(
            f"{split_path} has inconsistent lengths: "
            f"len(X)={len(X)}, len(y)={len(y)}, len(sample_ids)={len(sample_ids)}"
        )

    return SplitFeatures(X=X, y=y, sample_ids=sample_ids)


def load_medmnist_feature_dataset(data_dir: Path) -> MedMNISTFeatureDataset:
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    info = load_dataset_info(data_dir)
    label_map = parse_label_map(info["label_map"])
    official_counts = {str(key): int(val) for key, val in info["official_counts"].items()}

    dataset = MedMNISTFeatureDataset(
        dataset_name=str(info["dataset_name"]),
        size=int(info["size"]),
        resize_to=int(info.get("resize_to", info["size"])),
        label_map=label_map,
        official_counts=official_counts,
        feature_extractor=str(info["feature_extractor"]),
        train=load_split_features(data_dir, "train"),
        val=load_split_features(data_dir, "val"),
        test=load_split_features(data_dir, "test"),
    )

    expected_labels = sorted(label_map.keys())
    observed_labels = sorted(
        set(dataset.train.y.tolist()) | set(dataset.val.y.tolist()) | set(dataset.test.y.tolist())
    )
    if expected_labels != observed_labels:
        raise ValueError(
            f"Label mismatch for {dataset.dataset_name}: "
            f"expected {expected_labels}, observed {observed_labels}"
        )

    return dataset


def print_class_distribution(name: str, y: np.ndarray, label_names: Dict[int, str]):
    unique, counts = np.unique(y, return_counts=True)
    print(f"[INFO] {name} class distribution:")
    print(f"  total : {len(y)}")
    for label, count in zip(unique.tolist(), counts.tolist()):
        print(f"  {label_names[int(label)]}: {count}")


def stratified_subsample_split(
    split_name: str,
    split_data: SplitFeatures,
    max_samples: Optional[int],
    subset_seed: int,
) -> Tuple[SplitFeatures, np.ndarray]:
    total = len(split_data.y)
    indices = np.arange(total)

    if max_samples is None or max_samples >= total:
        chosen = indices
    else:
        classes = np.unique(split_data.y)
        if max_samples < len(classes):
            raise ValueError(
                f"{split_name} max_samples={max_samples} is smaller than the number of classes={len(classes)}."
            )
        chosen, _ = train_test_split(
            indices,
            train_size=max_samples,
            random_state=subset_seed,
            stratify=split_data.y,
        )
        chosen = np.sort(chosen)

    return (
        SplitFeatures(
            X=split_data.X[chosen],
            y=split_data.y[chosen],
            sample_ids=split_data.sample_ids[chosen],
        ),
        chosen,
    )


def build_subset_dataset(
    dataset: MedMNISTFeatureDataset,
    *,
    max_train_samples: Optional[int],
    max_val_samples: Optional[int],
    max_test_samples: Optional[int],
    subset_seed: int,
) -> Tuple[SplitFeatures, SplitFeatures, SplitFeatures, Dict[str, np.ndarray]]:
    train_split, train_idx = stratified_subsample_split(
        "train",
        dataset.train,
        max_train_samples,
        subset_seed,
    )
    val_split, val_idx = stratified_subsample_split(
        "val",
        dataset.val,
        max_val_samples,
        subset_seed + 1,
    )
    test_split, test_idx = stratified_subsample_split(
        "test",
        dataset.test,
        max_test_samples,
        subset_seed + 2,
    )

    return train_split, val_split, test_split, {"train": train_idx, "val": val_idx, "test": test_idx}


def summarize_medmnist_run(
    *,
    cfg_dict: Dict[str, Any],
    data_dir: Path,
    dataset: MedMNISTFeatureDataset,
    label_names: Dict[int, str],
    subset_indices: Dict[str, np.ndarray],
    train_split: SplitFeatures,
    val_split: SplitFeatures,
    test_split: SplitFeatures,
    artifacts: PreprocessingArtifacts,
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    test_metrics: Dict[str, Any],
    artifacts_dict: Dict[str, Any],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    labels = sorted(label_names.keys())
    summary = {
        "config": cfg_dict,
        "data_dir": project_relative(data_dir),
        "dataset_name": dataset.dataset_name,
        "size": dataset.size,
        "resize_to": dataset.resize_to,
        "feature_extractor": dataset.feature_extractor,
        "raw_size": dataset.size,
        "resized_image_size": dataset.resize_to,
        "label_definition": {str(label): label_names[label] for label in labels},
        "official_num_samples": dataset.official_counts,
        "subset_num_samples": {
            "train": int(len(train_split.y)),
            "val": int(len(val_split.y)),
            "test": int(len(test_split.y)),
        },
        "subset_class_distribution": {
            "train": {str(label): int((train_split.y == label).sum()) for label in labels},
            "val": {str(label): int((val_split.y == label).sum()) for label in labels},
            "test": {str(label): int((test_split.y == label).sum()) for label in labels},
        },
        "preprocessing": {
            "raw_feature_dim": int(train_split.X.shape[1]),
            "pca_dim": int(artifacts.X_train.shape[1]),
            "pca_explained_variance_ratio_sum": float(
                np.sum(artifacts.pca.explained_variance_ratio_)
            ),
            "minmax_train_range": [
                float(artifacts.X_train.min()),
                float(artifacts.X_train.max()),
            ],
            "scaler": "StandardScaler fitted on training split only",
            "pca": "PCA fitted on training split only",
            "minmax": "MinMaxScaler([0,1]) fitted on training split only",
        },
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "artifacts": artifacts_dict,
        "subset_indices": {name: indices.tolist() for name, indices in subset_indices.items()},
    }

    if extra:
        summary.update(extra)

    return summary
