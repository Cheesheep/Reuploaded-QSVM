import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.svm import SVC

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import PROJECT_ROOT
from src.train.multiclass3_common import (
    compute_multiclass_metrics,
    fit_train_only_preprocessing,
    load_level_mapping,
    load_patient_feature_dataset,
    make_run_dir,
    parse_levels,
    print_class_distribution,
    project_relative,
    save_json,
    save_split_predictions,
    split_patient_dataset,
    summarize_multiclass_run,
)
from src.train.train_qsvm import parse_class_weight


@dataclass
class MulticlassBaselineSVMConfig:
    feature_npz: str = "data/processed/dataset7/cnn_pca8_patient/patient_cnn512_features.npz"
    label_xlsx: str = "data/raw/dataset7_breast_ultrasound/labels.xlsx"
    levels: str = "2,3,4"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    kernel: str = "rbf"
    C: float = 1.0
    gamma: str = "scale"
    class_weight: Optional[str] = "balanced"
    results_dir: str = "results/baseline_svm_multiclass3"


def run_experiment(cfg: MulticlassBaselineSVMConfig):
    levels = parse_levels(cfg.levels)
    label_names = {level: f"L{level}" for level in levels}

    feature_npz = Path(cfg.feature_npz)
    if not feature_npz.is_absolute():
        feature_npz = PROJECT_ROOT / feature_npz

    label_xlsx = Path(cfg.label_xlsx)
    if not label_xlsx.is_absolute():
        label_xlsx = PROJECT_ROOT / label_xlsx

    level_map = load_level_mapping(label_xlsx, levels)
    X_raw, y_all, patient_ids_all = load_patient_feature_dataset(feature_npz, level_map)

    print("=" * 80)
    print("[INFO] Dataset7 multiclass baseline SVM")
    print("=" * 80)
    print(f"[INFO] Feature NPZ : {feature_npz}")
    print(f"[INFO] Label xlsx   : {label_xlsx}")
    print(f"[INFO] Levels      : {levels}")
    print(f"[INFO] Kernel      : {cfg.kernel}")
    print(f"[INFO] C           : {cfg.C}")
    print(f"[INFO] Gamma       : {cfg.gamma}")
    print(f"[INFO] Class weight: {cfg.class_weight}")
    print(f"[INFO] Raw feature shape: {X_raw.shape}")
    print_class_distribution("Filtered dataset", y_all, label_names)

    (X_train_raw, y_train, train_ids), (X_val_raw, y_val, val_ids), (X_test_raw, y_test, test_ids), split_indices = split_patient_dataset(
        X_raw,
        y_all,
        patient_ids_all,
        cfg.train_ratio,
        cfg.val_ratio,
        cfg.test_ratio,
        cfg.seed,
    )

    print_class_distribution("Train", y_train, label_names)
    print_class_distribution("Val", y_val, label_names)
    print_class_distribution("Test", y_test, label_names)

    artifacts = fit_train_only_preprocessing(
        X_train_raw,
        X_val_raw,
        X_test_raw,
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
    model.fit(artifacts.X_train, y_train)
    fit_time = time.time() - t0

    y_train_pred = model.predict(artifacts.X_train)
    y_val_pred = model.predict(artifacts.X_val)
    y_test_pred = model.predict(artifacts.X_test)

    y_train_proba = model.predict_proba(artifacts.X_train)
    y_val_proba = model.predict_proba(artifacts.X_val)
    y_test_proba = model.predict_proba(artifacts.X_test)

    train_metrics = compute_multiclass_metrics(y_train, y_train_pred, levels)
    val_metrics = compute_multiclass_metrics(y_val, y_val_pred, levels)
    test_metrics = compute_multiclass_metrics(y_test, y_test_pred, levels)

    print("[INFO] Train metrics:", json.dumps(train_metrics, ensure_ascii=False))
    print("[INFO] Val metrics  :", json.dumps(val_metrics, ensure_ascii=False))
    print("[INFO] Test metrics :", json.dumps(test_metrics, ensure_ascii=False))

    cw_name = "balanced" if cfg.class_weight == "balanced" else "none"
    gamma_name = str(cfg.gamma).replace("/", "_")
    run_name = f"dataset7_{'-'.join(label_names[level] for level in levels)}_{cfg.kernel}_svm_C{cfg.C}_gamma{gamma_name}_cw_{cw_name}"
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
        train_ids,
        y_train,
        y_train_pred,
        y_train_proba,
        levels,
    )
    val_pred_path = save_split_predictions(
        run_dir,
        "val",
        val_ids,
        y_val,
        y_val_pred,
        y_val_proba,
        levels,
    )
    test_pred_path = save_split_predictions(
        run_dir,
        "test",
        test_ids,
        y_test,
        y_test_pred,
        y_test_proba,
        levels,
    )

    summary = summarize_multiclass_run(
        cfg_dict=asdict(cfg),
        feature_npz=feature_npz,
        label_xlsx=label_xlsx,
        levels=levels,
        label_names=label_names,
        y_all=y_all,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        raw_feature_dim=int(X_raw.shape[1]),
        artifacts=artifacts,
        split_indices=split_indices,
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
            "model_family": "baseline_svm_multiclass3",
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
        description="Train Dataset7 patient-level L2/L3/L4 multiclass classical SVM baselines."
    )
    parser.add_argument(
        "--feature_npz",
        type=str,
        default="data/processed/dataset7/cnn_pca8_patient/patient_cnn512_features.npz",
        help="Path to patient-level 512-dim feature NPZ.",
    )
    parser.add_argument(
        "--label_xlsx",
        type=str,
        default="data/raw/dataset7_breast_ultrasound/labels.xlsx",
        help="Path to Dataset7 labels.xlsx.",
    )
    parser.add_argument(
        "--levels",
        type=str,
        default="2,3,4",
        help="Comma-separated class levels, e.g. 2,3,4.",
    )
    parser.add_argument("--train_ratio", type=float, default=0.70, help="Training split ratio.")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Validation split ratio.")
    parser.add_argument("--test_ratio", type=float, default=0.15, help="Test split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--kernel",
        type=str,
        default="rbf",
        choices=["linear", "rbf"],
        help="SVM kernel.",
    )
    parser.add_argument("--C", type=float, default=1.0, help="SVM C.")
    parser.add_argument(
        "--gamma",
        type=str,
        default="scale",
        help="SVM gamma. Ignored by linear kernel but still recorded.",
    )
    parser.add_argument(
        "--class_weight",
        type=str,
        default="balanced",
        choices=["balanced", "none"],
        help="SVM class_weight for multiclass training.",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results/baseline_svm_multiclass3",
        help="Directory for multiclass SVM results.",
    )

    args = parser.parse_args()
    cfg = MulticlassBaselineSVMConfig(
        feature_npz=args.feature_npz,
        label_xlsx=args.label_xlsx,
        levels=args.levels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        kernel=args.kernel,
        C=args.C,
        gamma=args.gamma,
        class_weight=parse_class_weight(args.class_weight),
        results_dir=args.results_dir,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()
