import argparse
import json
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import medmnist
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from medmnist import INFO
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import MEDMNIST_PROC_DIR, MEDMNIST_RAW_DIR, PROJECT_ROOT


SUPPORTED_MEDMNIST_DATASETS = (
    "pathmnist",
    "bloodmnist",
    "organamnist",
    "tissuemnist",
    "octmnist",
    "dermamnist",
)


@dataclass
class MedMNISTPreprocessConfig:
    dataset: str = "dermamnist"
    size: int = 224
    resize_to: int = 224
    root_dir: str = str(MEDMNIST_RAW_DIR)
    output_dir: str = str(MEDMNIST_PROC_DIR / "dermamnist" / "resnet18_from224_to224")
    seed: int = 42
    batch_size: int = 64
    num_workers: int = 4
    pretrained: bool = True
    download: bool = True
    overwrite: bool = True


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def validate_dataset_name(dataset_name: str) -> str:
    dataset_name = str(dataset_name).strip().lower()
    if dataset_name not in SUPPORTED_MEDMNIST_DATASETS:
        raise ValueError(
            f"Unsupported MedMNIST dataset={dataset_name}. "
            f"Expected one of {list(SUPPORTED_MEDMNIST_DATASETS)}."
        )
    return dataset_name


def validate_raw_size(size: int) -> int:
    valid_sizes = {28, 64, 128, 224}
    size = int(size)
    if size not in valid_sizes:
        raise ValueError(f"Unsupported MedMNIST raw size={size}. Expected one of {sorted(valid_sizes)}.")
    return size


def build_transform(image_size: int):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def build_resnet18_feature_extractor(pretrained: bool = True) -> nn.Module:
    try:
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
    except Exception:
        model = models.resnet18(pretrained=pretrained)
    return nn.Sequential(*list(model.children())[:-1])


class IndexedMedMNISTDataset(Dataset):
    def __init__(self, base_dataset, split_name: str):
        self.base_dataset = base_dataset
        self.split_name = split_name

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        label_value = int(np.asarray(label).reshape(-1)[0])
        sample_id = f"{self.split_name}_{idx:06d}"
        return {
            "image": image,
            "label": label_value,
            "sample_id": sample_id,
        }


def load_medmnist_split_datasets(
    dataset_name: str,
    size: int,
    root_dir: Path,
    download: bool,
    image_size: int,
) -> Tuple[Dict[str, Dataset], Dict[str, object]]:
    info = INFO[dataset_name]
    python_class = info["python_class"]
    data_class = getattr(medmnist, python_class)

    transform = build_transform(image_size)
    root_dir.mkdir(parents=True, exist_ok=True)

    base_datasets = {}
    wrapped = {}
    for split_name in ["train", "val", "test"]:
        base_dataset = data_class(
            split=split_name,
            size=size,
            root=str(root_dir),
            download=download,
            as_rgb=True,
            transform=transform,
        )
        base_datasets[split_name] = base_dataset
        wrapped[split_name] = IndexedMedMNISTDataset(base_dataset, split_name)

    return wrapped, info


@torch.no_grad()
def extract_split_features(
    dataset: Dataset,
    batch_size: int,
    num_workers: int,
    pretrained: bool,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = build_resnet18_feature_extractor(pretrained=pretrained).to(device)
    model.eval()

    features: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    sample_ids: List[str] = []

    for batch_idx, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        feats = model(images).flatten(start_dim=1)

        features.append(feats.cpu().numpy())
        labels.append(batch["label"].cpu().numpy().astype(np.int64))
        sample_ids.extend(list(batch["sample_id"]))

        if (batch_idx + 1) % 20 == 0:
            done = min((batch_idx + 1) * batch_size, len(dataset))
            print(f"[INFO] Extracted features: {done}/{len(dataset)}")

    return (
        np.concatenate(features, axis=0).astype(np.float32),
        np.concatenate(labels, axis=0).astype(np.int64),
        np.asarray(sample_ids).astype(str),
    )


def build_split_metadata(
    split_name: str,
    labels: np.ndarray,
    sample_ids: np.ndarray,
    label_map: Dict[int, str],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": split_name,
            "sample_id": sample_ids,
            "label": labels.astype(int),
            "label_name": [label_map[int(label)] for label in labels.tolist()],
        }
    )


def save_feature_split(output_dir: Path, split_name: str, X: np.ndarray, y: np.ndarray, sample_ids: np.ndarray):
    np.savez(
        output_dir / f"{split_name}_features.npz",
        X=X,
        y=y,
        sample_ids=sample_ids,
    )


def run_preprocessing(cfg: MedMNISTPreprocessConfig):
    dataset_name = validate_dataset_name(cfg.dataset)
    raw_size = validate_raw_size(cfg.size)
    output_dir = Path(cfg.output_dir)
    root_dir = Path(cfg.root_dir)

    set_seed(cfg.seed)

    print("=" * 80)
    print("[INFO] MedMNIST Preprocessing")
    print("=" * 80)
    print(f"[INFO] Project root : {PROJECT_ROOT}")
    print(f"[INFO] Dataset      : {dataset_name}")
    print(f"[INFO] Raw size     : {raw_size}")
    print(f"[INFO] Resize to    : {cfg.resize_to}")
    print(f"[INFO] Root dir     : {root_dir}")
    print(f"[INFO] Output dir   : {output_dir}")
    print(f"[INFO] Batch size   : {cfg.batch_size}")
    print(f"[INFO] Num workers  : {cfg.num_workers}")
    print(f"[INFO] Pretrained   : {cfg.pretrained}")
    print("=" * 80)

    if output_dir.exists() and not cfg.overwrite:
        raise FileExistsError(f"Output directory already exists and overwrite=False: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    root_dir.mkdir(parents=True, exist_ok=True)

    datasets, info = load_medmnist_split_datasets(
        dataset_name=dataset_name,
        size=raw_size,
        root_dir=root_dir,
        download=cfg.download,
        image_size=cfg.resize_to,
    )

    label_map = {int(key): str(value) for key, value in info["label"].items()}
    official_counts = {split: int(len(dataset)) for split, dataset in datasets.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Label map   : {json.dumps(label_map, ensure_ascii=False)}")
    print(f"[INFO] Split sizes : {official_counts}")

    metadata_frames = []
    feature_shapes = {}
    started_at = time.time()

    for split_name in ["train", "val", "test"]:
        print("-" * 80)
        print(f"[INFO] Extracting {split_name} split")
        X, y, sample_ids = extract_split_features(
            dataset=datasets[split_name],
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pretrained=cfg.pretrained,
            device=device,
        )
        save_feature_split(output_dir, split_name, X, y, sample_ids)
        metadata_frames.append(build_split_metadata(split_name, y, sample_ids, label_map))
        feature_shapes[split_name] = list(X.shape)
        print(f"[INFO] {split_name} feature shape: {X.shape}")

    split_metadata = pd.concat(metadata_frames, axis=0, ignore_index=True)
    split_metadata_path = output_dir / "split_metadata.csv"
    split_metadata.to_csv(split_metadata_path, index=False, encoding="utf-8-sig")

    dataset_info = {
        "config": asdict(cfg),
        "dataset_name": dataset_name,
        "python_class": info["python_class"],
        "task": info.get("task"),
        "size": raw_size,
        "raw_size": raw_size,
        "resize_to": int(cfg.resize_to),
        "feature_extractor": "resnet18_imagenet" if cfg.pretrained else "resnet18_random_init",
        "label_map": {str(key): value for key, value in label_map.items()},
        "official_counts": official_counts,
        "feature_shapes": feature_shapes,
        "n_channels": info.get("n_channels"),
        "n_classes": len(label_map),
        "preprocessing": {
            "as_rgb": True,
            "transform": f"Resize({cfg.resize_to},{cfg.resize_to}) -> ToTensor -> ImageNet Normalize",
        },
        "files": {
            "train_features_npz": str(project_relative(output_dir / "train_features.npz")),
            "val_features_npz": str(project_relative(output_dir / "val_features.npz")),
            "test_features_npz": str(project_relative(output_dir / "test_features.npz")),
            "split_metadata_csv": str(project_relative(split_metadata_path)),
        },
        "elapsed_sec": float(time.time() - started_at),
    }

    dataset_info_path = output_dir / "dataset_info.json"
    with open(dataset_info_path, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)

    print("-" * 80)
    print("[INFO] Saved MedMNIST feature files:")
    print(f"  train_features.npz : {output_dir / 'train_features.npz'}")
    print(f"  val_features.npz   : {output_dir / 'val_features.npz'}")
    print(f"  test_features.npz  : {output_dir / 'test_features.npz'}")
    print(f"  split_metadata.csv : {split_metadata_path}")
    print(f"  dataset_info.json  : {dataset_info_path}")
    print("=" * 80)
    print("[INFO] MedMNIST preprocessing completed successfully.")
    print("=" * 80)


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess MedMNIST data into split-wise ResNet18 features."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dermamnist",
        choices=list(SUPPORTED_MEDMNIST_DATASETS),
        help="MedMNIST dataset name.",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=224,
        choices=[28, 64, 128, 224],
        help="Official MedMNIST raw package size.",
    )
    parser.add_argument(
        "--resize_to",
        type=int,
        default=224,
        help="Image size used before ResNet18 feature extraction.",
    )
    parser.add_argument(
        "--root_dir",
        type=str,
        default=str(MEDMNIST_RAW_DIR),
        help="Directory for downloaded MedMNIST raw files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(MEDMNIST_PROC_DIR / "dermamnist" / "resnet18_from224_to224"),
        help="Directory for extracted split-wise features.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--no_download", action="store_true")
    parser.add_argument("--no_overwrite", action="store_true")

    args = parser.parse_args()
    default_output = MEDMNIST_PROC_DIR / args.dataset / f"resnet18_from{args.size}_to{args.resize_to}"
    cfg = MedMNISTPreprocessConfig(
        dataset=args.dataset,
        size=args.size,
        resize_to=args.resize_to,
        root_dir=args.root_dir,
        output_dir=args.output_dir
        if args.output_dir != str(MEDMNIST_PROC_DIR / "dermamnist" / "resnet18_from224_to224")
        else str(default_output),
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pretrained=not args.no_pretrained,
        download=not args.no_download,
        overwrite=not args.no_overwrite,
    )
    run_preprocessing(cfg)


if __name__ == "__main__":
    main()
