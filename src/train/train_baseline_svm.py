# src/train/train_baseline_svm.py

"""
Classical SVM baseline for processed datasets.

This script supports both:
    1. UCI PCA8 dataset
    2. Dataset7 breast ultrasound patient-level CNN-PCA8 dataset

Expected processed data directory:
    data/processed/xxx/
    ├── train.npz
    ├── val.npz
    └── test.npz

Each npz file should contain:
    X: feature matrix, shape [N, D]
    y: binary labels, shape [N]
    patient_ids: optional, shape [N]

For Dataset7:
    y = 0: benign
    y = 1: malignant

Main functions:
    - fixed RBF-SVM baseline
    - optional grid search over C and gamma
    - evaluation on train / val / test
    - medical classification metrics:
        Accuracy
        Balanced Accuracy
        AUC
        Precision
        Recall / Sensitivity
        Specificity
        F1
        Confusion Matrix
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import joblib
import numpy as np

from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import PROJECT_ROOT, UCI_PROC_DIR, RESULTS_DIR

# ============================================================
# Config
# ============================================================
@dataclass
class BaselineSVMConfig:
    data_dir: str = str(UCI_PROC_DIR)

    kernel: str = "rbf"
    C: float = 1.0
    gamma: str = "scale"

    class_weight: Optional[str] = "balanced"

    grid: bool = False
    cv: int = 5

    seed: int = 42

    output_dir: str = str(RESULTS_DIR / "baseline_svm")

    probability: bool = True

# ============================================================
# Data Loading
# ============================================================
def load_npz_split(path: Path) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Load one split from npz.

    Expected keys:
        X
        y
        patient_ids optional
    """
    if not path.exists():
        raise FileNotFoundError(f"未找到数据文件: {path}")

    data = np.load(path, allow_pickle=True)

    if "X" not in data or "y" not in data:
        raise KeyError(f"{path} 中必须包含 'X' 和 'y' 两个数组。当前 keys={list(data.keys())}")

    X = data["X"]
    y = data["y"].astype(int)

    patient_ids = data["patient_ids"] if "patient_ids" in data else None

    return X, y, patient_ids

def load_processed_dataset(proc_dir: Path):
    """
    Load train / val / test npz files from a processed dataset directory.
    """
    train_path = proc_dir / "train.npz"
    val_path = proc_dir / "val.npz"
    test_path = proc_dir / "test.npz"

    X_train, y_train, train_ids = load_npz_split(train_path)
    X_val, y_val, val_ids = load_npz_split(val_path)
    X_test, y_test, test_ids = load_npz_split(test_path)

    print("=" * 80)
    print("[INFO] Loaded processed dataset")
    print("=" * 80)
    print(f"[INFO] Data dir      : {proc_dir}")
    print(f"[INFO] X_train shape : {X_train.shape}")
    print(f"[INFO] X_val shape   : {X_val.shape}")
    print(f"[INFO] X_test shape  : {X_test.shape}")
    print(f"[INFO] y_train shape : {y_train.shape}")
    print(f"[INFO] y_val shape   : {y_val.shape}")
    print(f"[INFO] y_test shape  : {y_test.shape}")

    print("[INFO] Train label distribution:")
    print_label_distribution(y_train)

    print("[INFO] Val label distribution:")
    print_label_distribution(y_val)

    print("[INFO] Test label distribution:")
    print_label_distribution(y_test)

    return (
        X_train,
        y_train,
        train_ids,
        X_val,
        y_val,
        val_ids,
        X_test,
        y_test,
        test_ids,
    )

def print_label_distribution(y: np.ndarray):
    """
    Print binary label distribution.
    """
    unique, counts = np.unique(y, return_counts=True)
    dist = dict(zip(unique.tolist(), counts.tolist()))

    benign = dist.get(0, 0)
    malignant = dist.get(1, 0)
    total = len(y)

    print(f"  total       : {total}")
    print(f"  benign(0)   : {benign}")
    print(f"  malignant(1): {malignant}")

# ============================================================
# Metrics
# ============================================================
def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute binary classification metrics.

    Positive class:
        1 = malignant

    Confusion matrix convention:
        [[TN, FP],
         [FN, TP]]
    """
    labels = [0, 1]

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if cm.shape != (2, 2):
        raise ValueError(f"混淆矩阵形状异常: {cm.shape}")

    tn, fp, fn, tp = cm.ravel()

    accuracy = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)

    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)

    # malignant recall
    sensitivity = recall_score(y_true, y_pred, pos_label=1, zero_division=0)

    # benign recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    auc = None
    if y_score is not None:
        # AUC 需要 y_true 同时包含 0 和 1
        if len(np.unique(y_true)) == 2:
            try:
                auc = roc_auc_score(y_true, y_score)
            except Exception:
                auc = None

    metrics = {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_acc),
        "auc": None if auc is None else float(auc),
        "precision": float(precision),
        "recall": float(sensitivity),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "confusion_matrix": cm.tolist(),
    }

    return metrics

def print_metrics(split_name: str, metrics: Dict[str, Any]):
    """
    Pretty print metrics.
    """
    print("\n" + "-" * 80)
    print(f"[RESULT] {split_name}")
    print("-" * 80)
    print(f"Accuracy          : {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy : {metrics['balanced_accuracy']:.4f}")

    if metrics["auc"] is not None:
        print(f"AUC               : {metrics['auc']:.4f}")
    else:
        print("AUC               : N/A")

    print(f"Precision         : {metrics['precision']:.4f}")
    print(f"Recall/Sensitivity: {metrics['sensitivity']:.4f}")
    print(f"Specificity       : {metrics['specificity']:.4f}")
    print(f"F1-score          : {metrics['f1']:.4f}")
    print("Confusion Matrix  :")
    print("  [[TN, FP],")
    print("   [FN, TP]]")
    print(f"  {metrics['confusion_matrix']}")

def get_decision_scores(model: SVC, X: np.ndarray) -> Optional[np.ndarray]:
    """
    Get continuous scores for AUC.

    Priority:
        1. predict_proba[:, 1]
        2. decision_function
    """
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            if proba.shape[1] == 2:
                return proba[:, 1]
        except Exception:
            pass

    if hasattr(model, "decision_function"):
        try:
            scores = model.decision_function(X)
            return scores
        except Exception:
            pass

    return None

def evaluate_model(
    model: SVC,
    X: np.ndarray,
    y: np.ndarray,
    split_name: str,
) -> Dict[str, Any]:
    """
    Evaluate model on one split.
    """
    y_pred = model.predict(X)
    y_score = get_decision_scores(model, X)

    metrics = compute_binary_metrics(
        y_true=y,
        y_pred=y_pred,
        y_score=y_score,
    )

    print_metrics(split_name, metrics)

    print("\n[INFO] Classification report:")
    print(
        classification_report(
            y,
            y_pred,
            labels=[0, 1],
            target_names=["benign(0)", "malignant(1)"],
            zero_division=0,
        )
    )

    return metrics

# ============================================================
# Training
# ============================================================
def build_fixed_svm(cfg: BaselineSVMConfig) -> SVC:
    """
    Build fixed RBF-SVM.
    """
    model = SVC(
        kernel=cfg.kernel,
        C=cfg.C,
        gamma=cfg.gamma,
        class_weight=cfg.class_weight,
        probability=cfg.probability,
        random_state=cfg.seed,
    )

    return model

def run_grid_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    cfg: BaselineSVMConfig,
) -> GridSearchCV:
    """
    Run grid search for SVM hyperparameters.

    Note:
        Because Dataset7 has very few malignant patients,
        cv must not exceed the number of minority class samples.
    """
    minority_count = int(np.min(np.bincount(y_train)))

    cv = min(cfg.cv, minority_count)

    if cv < 2:
        raise ValueError(
            f"少数类样本数过少，无法进行交叉验证。minority_count={minority_count}, cv={cv}"
        )

    print(f"[INFO] GridSearchCV uses cv={cv}")

    base_model = SVC(
        kernel=cfg.kernel,
        class_weight=cfg.class_weight,
        probability=cfg.probability,
        random_state=cfg.seed,
    )

    # 对 PCA8 特征来说，这个搜索范围通常足够作为第一阶段 baseline。
    param_grid = {
        "C": [0.01, 0.1, 1.0, 10.0, 100.0],
        "gamma": ["scale", "auto", 0.001, 0.01, 0.1, 1.0],
    }

    scoring = "balanced_accuracy"

    cv_strategy = StratifiedKFold(
        n_splits=cv,
        shuffle=True,
        random_state=cfg.seed,
    )

    grid = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv_strategy,
        n_jobs=-1,
        refit=True,
        verbose=2,
    )

    print("[INFO] Starting GridSearchCV...")
    t0 = time.time()
    grid.fit(X_train, y_train)
    elapsed = time.time() - t0

    print("[INFO] GridSearchCV finished.")
    print(f"[INFO] Grid search time: {elapsed:.2f} sec")
    print(f"[INFO] Best params: {grid.best_params_}")
    print(f"[INFO] Best CV score ({scoring}): {grid.best_score_:.4f}")

    return grid

# ============================================================
# Save Results
# ============================================================
def make_output_dir(cfg: BaselineSVMConfig) -> Path:
    """
    Create output directory.
    """
    output_dir = Path(cfg.output_dir)

    dataset_name = Path(cfg.data_dir).name

    timestamp = time.strftime("%Y%m%d_%H%M%S")

    if cfg.grid:
        run_name = f"{dataset_name}_rbf_svm_grid_{timestamp}"
    else:
        cw = "balanced" if cfg.class_weight == "balanced" else "none"
        gamma_str = str(cfg.gamma).replace("/", "_")
        run_name = f"{dataset_name}_rbf_svm_C{cfg.C}_gamma{gamma_str}_cw_{cw}_{timestamp}"

    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    return run_dir

def save_results(
    run_dir: Path,
    cfg: BaselineSVMConfig,
    model: SVC,
    metrics: Dict[str, Dict[str, Any]],
    extra_info: Optional[Dict[str, Any]] = None,
):
    """
    Save model, config, and metrics.
    """
    model_path = run_dir / "model.joblib"
    config_path = run_dir / "config.json"
    metrics_path = run_dir / "metrics.json"

    joblib.dump(model, model_path)

    config_dict = asdict(cfg)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2, ensure_ascii=False)

    result_dict = {
        "config": config_dict,
        "metrics": metrics,
        "extra_info": extra_info or {},
        "label_definition": {
            "0": "benign",
            "1": "malignant",
            "positive_class": "malignant(1)",
        },
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(result_dict, f, indent=2, ensure_ascii=False)

    print("\n[INFO] Results saved:")
    print(f"  run_dir     : {run_dir}")
    print(f"  model       : {model_path}")
    print(f"  config      : {config_path}")
    print(f"  metrics     : {metrics_path}")

# ============================================================
# Main Experiment
# ============================================================
def run_experiment(cfg: BaselineSVMConfig):
    """
    Run baseline SVM experiment.
    """
    print("=" * 80)
    print("[INFO] Baseline Classical SVM")
    print("=" * 80)
    print(f"[INFO] Project root : {PROJECT_ROOT}")
    print(f"[INFO] Data dir     : {cfg.data_dir}")
    print(f"[INFO] Kernel       : {cfg.kernel}")
    print(f"[INFO] C            : {cfg.C}")
    print(f"[INFO] Gamma        : {cfg.gamma}")
    print(f"[INFO] Class weight : {cfg.class_weight}")
    print(f"[INFO] Grid search  : {cfg.grid}")
    print("=" * 80)

    data_dir = Path(cfg.data_dir)

    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    (
        X_train,
        y_train,
        train_ids,
        X_val,
        y_val,
        val_ids,
        X_test,
        y_test,
        test_ids,
    ) = load_processed_dataset(data_dir)

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------
    if cfg.grid:
        grid = run_grid_search(X_train, y_train, cfg)
        model = grid.best_estimator_

        extra_info = {
            "grid_best_params": grid.best_params_,
            "grid_best_score": float(grid.best_score_),
            "grid_scoring": "balanced_accuracy",
        }

    else:
        model = build_fixed_svm(cfg)

        print("[INFO] Training fixed SVM...")
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0
        print(f"[INFO] Training finished in {elapsed:.2f} sec")

        extra_info = {}

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------
    metrics = {}

    metrics["train"] = evaluate_model(
        model=model,
        X=X_train,
        y=y_train,
        split_name="Train",
    )

    metrics["val"] = evaluate_model(
        model=model,
        X=X_val,
        y=y_val,
        split_name="Validation",
    )

    metrics["test"] = evaluate_model(
        model=model,
        X=X_test,
        y=y_test,
        split_name="Test",
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------
    run_dir = make_output_dir(cfg)

    save_results(
        run_dir=run_dir,
        cfg=cfg,
        model=model,
        metrics=metrics,
        extra_info=extra_info,
    )

    return model, metrics

# ============================================================
# CLI
# ============================================================
def parse_class_weight(value: str) -> Optional[str]:
    """
    Parse class_weight argument.

    Supported:
        balanced
        none
        None
    """
    if value is None:
        return None

    value = str(value).strip().lower()

    if value in ["balanced", "balance"]:
        return "balanced"

    if value in ["none", "null", "no", "false", "0"]:
        return None

    raise ValueError(
        f"不支持的 class_weight={value}。请选择 'balanced' 或 'none'。"
    )

def main():
    parser = argparse.ArgumentParser(
        description="Train classical RBF-SVM baseline on processed PCA features."
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(UCI_PROC_DIR),
        help=(
            "Processed dataset directory containing train.npz, val.npz, test.npz. "
            "Example: data/processed/dataset7/cnn_pca8_patient"
        ),
    )

    parser.add_argument(
        "--kernel",
        type=str,
        default="rbf",
        choices=["rbf", "linear", "poly", "sigmoid"],
        help="SVM kernel.",
    )

    parser.add_argument(
        "--C",
        type=float,
        default=1.0,
        help="SVM regularization parameter C.",
    )

    parser.add_argument(
        "--gamma",
        type=str,
        default="scale",
        help=(
            "Kernel coefficient. Use 'scale', 'auto', or a numeric string such as '0.01'. "
            "For GridSearchCV, this value is ignored."
        ),
    )

    parser.add_argument(
        "--class_weight",
        type=str,
        default="balanced",
        choices=["balanced", "none"],
        help="Use class_weight='balanced' or no class weighting.",
    )

    parser.add_argument(
        "--grid",
        action="store_true",
        help="Run GridSearchCV for C and gamma.",
    )

    parser.add_argument(
        "--cv",
        type=int,
        default=5,
        help="Number of CV folds for grid search.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(RESULTS_DIR / "baseline_svm"),
        help="Directory to save baseline SVM results.",
    )

    parser.add_argument(
        "--no_probability",
        action="store_true",
        help="Disable probability=True. AUC will use decision_function if available.",
    )

    args = parser.parse_args()

    # gamma can be 'scale', 'auto', or float
    gamma_value: Any
    if args.gamma in ["scale", "auto"]:
        gamma_value = args.gamma
    else:
        try:
            gamma_value = float(args.gamma)
        except ValueError:
            raise ValueError(
                f"--gamma 必须是 'scale', 'auto' 或可转为 float 的数值字符串，当前为: {args.gamma}"
            )

    cfg = BaselineSVMConfig(
        data_dir=args.data_dir,
        kernel=args.kernel,
        C=args.C,
        gamma=gamma_value,
        class_weight=parse_class_weight(args.class_weight),
        grid=args.grid,
        cv=args.cv,
        seed=args.seed,
        output_dir=args.output_dir,
        probability=not args.no_probability,
    )

    run_experiment(cfg)

if __name__ == "__main__":
    main()
