import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import joblib
from sklearn.svm import SVC

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import MEDMNIST_PROC_DIR, MEDMNIST_RESULTS_DIR, PROJECT_ROOT
from src.train.medmnist_common import (
    build_subset_dataset,
    fit_train_only_preprocessing,
    load_medmnist_feature_dataset,
    make_run_dir,
    print_class_distribution,
    project_relative,
    save_json,
    save_split_predictions,
    summarize_medmnist_run,
    compute_multiclass_metrics,
)
from src.train.train_qsvm import parse_class_weight


@dataclass
class MedMNISTBaselineSVMConfig:
    data_dir: str = str(MEDMNIST_PROC_DIR / "dermamnist" / "resnet18_size224")
    seed: int = 42
    subset_seed: int = 42
    max_train_samples: Optional[int] = 384
    max_val_samples: Optional[int] = 96
    max_test_samples: Optional[int] = 192
    kernel: str = "rbf"
    C: float = 1.0
    gamma: str = "scale"
    class_weight: Optional[str] = "balanced"
    results_dir: str = str(MEDMNIST_RESULTS_DIR / "baseline_svm")


def run_experiment(cfg: MedMNISTBaselineSVMConfig):
    data_dir = Path(cfg.data_dir)
    dataset = load_medmnist_feature_dataset(data_dir)
    label_names = dataset.label_map

    print("=" * 80)
    print("[INFO] MedMNIST baseline SVM")
    print("=" * 80)
    print(f"[INFO] Data dir      : {data_dir}")
    print(f"[INFO] Dataset       : {dataset.dataset_name}")
    print(f"[INFO] Size          : {dataset.size}")
    print(f"[INFO] Kernel        : {cfg.kernel}")
    print(f"[INFO] C             : {cfg.C}")
    print(f"[INFO] Gamma         : {cfg.gamma}")
    print(f"[INFO] Class weight  : {cfg.class_weight}")
    print(f"[INFO] Subset seed   : {cfg.subset_seed}")

    train_split, val_split, test_split, subset_indices = build_subset_dataset(
        dataset,
        max_train_samples=cfg.max_train_samples,
        max_val_samples=cfg.max_val_samples,
        max_test_samples=cfg.max_test_samples,
        subset_seed=cfg.subset_seed,
    )

    print_class_distribution("Train subset", train_split.y, label_names)
    print_class_distribution("Val subset", val_split.y, label_names)
    print_class_distribution("Test subset", test_split.y, label_names)

    artifacts = fit_train_only_preprocessing(
        train_split.X,
        val_split.X,
        test_split.X,
        pca_dim=8,
        seed=cfg.seed,
    )

    t0 = time.time()
    model = SVC(
        kernel=cfg.kernel,
        C=cfg.C,
        gamma=cfg.gamma,
        probability=True,
        class_weight=cfg.class_weight,
        random_state=cfg.seed,
    )
    model.fit(artifacts.X_train, train_split.y)
    fit_time = time.time() - t0

    y_train_pred = model.predict(artifacts.X_train)
    y_val_pred = model.predict(artifacts.X_val)
    y_test_pred = model.predict(artifacts.X_test)

    y_train_proba = model.predict_proba(artifacts.X_train)
    y_val_proba = model.predict_proba(artifacts.X_val)
    y_test_proba = model.predict_proba(artifacts.X_test)

    labels = sorted(label_names.keys())
    train_metrics = compute_multiclass_metrics(train_split.y, y_train_pred, labels)
    val_metrics = compute_multiclass_metrics(val_split.y, y_val_pred, labels)
    test_metrics = compute_multiclass_metrics(test_split.y, y_test_pred, labels)

    print("[INFO] Train metrics:", json.dumps(train_metrics, ensure_ascii=False))
    print("[INFO] Val metrics  :", json.dumps(val_metrics, ensure_ascii=False))
    print("[INFO] Test metrics :", json.dumps(test_metrics, ensure_ascii=False))

    cw_name = "balanced" if cfg.class_weight == "balanced" else "none"
    gamma_name = str(cfg.gamma).replace("/", "_")
    run_name = (
        f"{dataset.dataset_name}_size{dataset.size}_{cfg.kernel}_svm_C{cfg.C}_"
        f"gamma{gamma_name}_cw_{cw_name}_t{len(train_split.y)}_v{len(val_split.y)}_te{len(test_split.y)}"
    )
    run_dir = make_run_dir(Path(cfg.results_dir), run_name)

    model_path = run_dir / "model.joblib"
    scaler_path = run_dir / "scaler.joblib"
    pca_path = run_dir / "pca.joblib"
    minmax_path = run_dir / "minmax.joblib"

    joblib.dump(model, model_path)
    joblib.dump(artifacts.scaler_std, scaler_path)
    joblib.dump(artifacts.pca, pca_path)
    joblib.dump(artifacts.scaler_mm, minmax_path)

    train_pred_path = save_split_predictions(
        run_dir,
        "train",
        train_split.sample_ids,
        train_split.y,
        y_train_pred,
        y_train_proba,
        labels,
    )
    val_pred_path = save_split_predictions(
        run_dir,
        "val",
        val_split.sample_ids,
        val_split.y,
        y_val_pred,
        y_val_proba,
        labels,
    )
    test_pred_path = save_split_predictions(
        run_dir,
        "test",
        test_split.sample_ids,
        test_split.y,
        y_test_pred,
        y_test_proba,
        labels,
    )

    summary = summarize_medmnist_run(
        cfg_dict=asdict(cfg),
        data_dir=data_dir if data_dir.is_absolute() else PROJECT_ROOT / data_dir,
        dataset=dataset,
        label_names=label_names,
        subset_indices=subset_indices,
        train_split=train_split,
        val_split=val_split,
        test_split=test_split,
        artifacts=artifacts,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        artifacts_dict={
            "run_dir": project_relative(run_dir),
            "model": project_relative(model_path),
            "scaler": project_relative(scaler_path),
            "pca": project_relative(pca_path),
            "minmax": project_relative(minmax_path),
            "train_predictions": project_relative(train_pred_path),
            "val_predictions": project_relative(val_pred_path),
            "test_predictions": project_relative(test_pred_path),
        },
        extra={
            "model_family": "medmnist_baseline_svm",
            "fit_time_sec": float(fit_time),
            "svm": {
                "kernel": cfg.kernel,
                "C": float(cfg.C),
                "gamma": str(cfg.gamma),
                "class_weight": cfg.class_weight,
                "classes_": model.classes_.astype(int).tolist(),
            },
        },
    )

    summary_path = run_dir / "summary.json"
    save_json(summary_path, summary)

    print(f"[INFO] Saved run dir: {run_dir}")
    print(f"[INFO] Summary path : {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train MedMNIST classical SVM baselines on split-wise CNN features."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(MEDMNIST_PROC_DIR / "dermamnist" / "resnet18_size224"),
        help="Directory containing train_features.npz, val_features.npz, test_features.npz.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset_seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=384)
    parser.add_argument("--max_val_samples", type=int, default=96)
    parser.add_argument("--max_test_samples", type=int, default=192)
    parser.add_argument("--kernel", type=str, default="rbf", choices=["linear", "rbf"])
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--gamma", type=str, default="scale")
    parser.add_argument(
        "--class_weight",
        type=str,
        default="balanced",
        choices=["balanced", "none"],
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=str(MEDMNIST_RESULTS_DIR / "baseline_svm"),
    )

    args = parser.parse_args()
    cfg = MedMNISTBaselineSVMConfig(
        data_dir=args.data_dir,
        seed=args.seed,
        subset_seed=args.subset_seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        kernel=args.kernel,
        C=args.C,
        gamma=args.gamma,
        class_weight=parse_class_weight(args.class_weight),
        results_dir=args.results_dir,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()
