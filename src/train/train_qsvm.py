# src/train/train_qsvm.py
import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Tuple, Dict, Optional, Any

import numpy as np
from tqdm import tqdm
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, confusion_matrix,
    balanced_accuracy_score
)

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import PROJECT_ROOT, UCI_PROC_DIR

# =========================
# Config
# =========================
@dataclass
class QSVMConfig:
    seed: int = 42
    n_qubits: int = 4
    k_reupload: int = 1                  # 先1，再2
    use_shots: bool = False              # False: exact statevector
    shots: int = 2048
    C_svm: float = 1.0
    results_dir: str = "results/qsvm"

    # 新增：数据目录。默认仍然使用原 UCI 数据，不破坏旧流程。
    data_dir: str = str(UCI_PROC_DIR)

    # 新增：类别权重。Dataset7 恶性样本很少，建议 balanced。
    # 若希望完全复现原 UCI 版本，可设为 "none"。
    class_weight: Optional[str] = None

# =========================
# Data Loading
# =========================
def load_processed_dataset(data_dir: Path):
    """
    通用预处理数据读取函数。

    兼容：
        1. 原 UCI PCA8 数据
        2. Dataset7 乳腺超声患者级 CNN-PCA8 数据

    要求 data_dir 下包含：
        train.npz
        val.npz
        test.npz

    每个 npz 至少包含：
        X
        y

    可选包含：
        patient_ids
    """
    train_path = data_dir / "train.npz"
    val_path = data_dir / "val.npz"
    test_path = data_dir / "test.npz"

    if not train_path.exists() or not val_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"未找到预处理数据。\n"
            f"期望路径: {data_dir}\n"
            f"需要包含: train.npz, val.npz, test.npz\n"
            f"如果使用 UCI，请先运行: python src/preprocessing/uci_preprocess.py\n"
            f"如果使用 Dataset7，请先运行: python src/preprocessing/dataset7_preprocess.py"
        )

    train_npz = np.load(train_path, allow_pickle=True)
    val_npz = np.load(val_path, allow_pickle=True)
    test_npz = np.load(test_path, allow_pickle=True)

    for split_name, npz_obj in [
        ("train", train_npz),
        ("val", val_npz),
        ("test", test_npz),
    ]:
        if "X" not in npz_obj or "y" not in npz_obj:
            raise KeyError(
                f"{split_name}.npz 中必须包含 'X' 和 'y' 两个数组。"
                f"当前 keys={list(npz_obj.keys())}"
            )

    X_train, y_train = train_npz["X"], train_npz["y"]
    X_val, y_val = val_npz["X"], val_npz["y"]
    X_test, y_test = test_npz["X"], test_npz["y"]

    X_train = X_train.astype(np.float64)
    X_val = X_val.astype(np.float64)
    X_test = X_test.astype(np.float64)

    y_train = y_train.astype(int)
    y_val = y_val.astype(int)
    y_test = y_test.astype(int)

    # 基本检查：原始 QSVM 代码的量子编码固定为 8维 -> 4 qubits
    if X_train.shape[1] != 8:
        raise ValueError(
            f"当前 QSVM 特征映射要求输入维度为 8，"
            f"但 X_train.shape[1] = {X_train.shape[1]}。\n"
            f"请确认 Dataset7 预处理时使用了 --pca_dim 8，"
            f"或者修改量子线路编码方式。"
        )

    if X_val.shape[1] != 8 or X_test.shape[1] != 8:
        raise ValueError(
            f"验证集或测试集维度不是 8。"
            f"X_val.shape={X_val.shape}, X_test.shape={X_test.shape}"
        )

    print("=" * 80)
    print("[INFO] Loaded processed dataset")
    print("=" * 80)
    print(f"[INFO] Data dir      : {data_dir}")
    print(f"[INFO] X_train shape : {X_train.shape}")
    print(f"[INFO] X_val shape   : {X_val.shape}")
    print(f"[INFO] X_test shape  : {X_test.shape}")

    print("[INFO] Train label distribution:")
    print_label_distribution(y_train)

    print("[INFO] Val label distribution:")
    print_label_distribution(y_val)

    print("[INFO] Test label distribution:")
    print_label_distribution(y_test)

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def load_processed_uci(uci_proc_dir: Path):
    """
    保留原函数名，兼容旧代码调用。

    实际上转发到通用读取函数 load_processed_dataset。
    """
    return load_processed_dataset(uci_proc_dir)

def print_label_distribution(y: np.ndarray):
    unique, counts = np.unique(y, return_counts=True)
    dist = dict(zip(unique.tolist(), counts.tolist()))

    total = len(y)
    class0 = dist.get(0, 0)
    class1 = dist.get(1, 0)

    print(f"  total : {total}")
    print(f"  class 0: {class0}")
    print(f"  class 1: {class1}")

# =========================
# Quantum Circuit
# =========================
def add_encoding_layer(qc: QuantumCircuit, x8: np.ndarray):
    """
    8-dim -> 4 qubits:
      q0: RY(pi*x0), RZ(pi*x1)
      q1: RY(pi*x2), RZ(pi*x3)
      q2: RY(pi*x4), RZ(pi*x5)
      q3: RY(pi*x6), RZ(pi*x7)
    """
    for q in range(4):
        qc.ry(np.pi * x8[2 * q], q)
        qc.rz(np.pi * x8[2 * q + 1], q)

def add_variational_layer(qc: QuantumCircuit, theta: np.ndarray):
    """
    theta shape: (4, 2), each qubit -> [RY, RZ]
    entanglement: linear chain 0->1->2->3
    """
    for q in range(4):
        qc.ry(theta[q, 0], q)
        qc.rz(theta[q, 1], q)

    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(2, 3)

def build_feature_map_circuit(x8: np.ndarray, k: int, thetas: np.ndarray) -> QuantumCircuit:
    """
    U(x) = Π_{r=1..k} [ U_var(theta_r) * U_enc(x) ]
    thetas shape: (k, 4, 2)
    """
    qc = QuantumCircuit(4)
    for r in range(k):
        add_encoding_layer(qc, x8)
        add_variational_layer(qc, thetas[r])
    return qc

# =========================
# Kernel: direct inverse
# K(xi,xj) = P(|0000>) after U(xi) U^\dagger(xj)
# =========================
def kernel_entry_exact(xi, xj, k, thetas):
    u_i = build_feature_map_circuit(xi, k, thetas)
    u_j = build_feature_map_circuit(xj, k, thetas)

    qc = QuantumCircuit(4)
    qc.compose(u_i, inplace=True)
    qc.compose(u_j.inverse(), inplace=True)

    sv = Statevector.from_instruction(qc)
    probs = sv.probabilities_dict()
    return float(probs.get("0000", 0.0))

def kernel_entry_shots(xi, xj, k, thetas, shots=2048, seed=42):
    u_i = build_feature_map_circuit(xi, k, thetas)
    u_j = build_feature_map_circuit(xj, k, thetas)

    qc = QuantumCircuit(4, 4)
    qc.compose(u_i, inplace=True)
    qc.compose(u_j.inverse(), inplace=True)
    qc.measure([0, 1, 2, 3], [0, 1, 2, 3])

    sim = AerSimulator(seed_simulator=seed)
    result = sim.run(qc, shots=shots).result()
    counts = result.get_counts()
    return float(counts.get("0000", 0) / shots)

def compute_kernel_matrix(
    XA: np.ndarray,
    XB: np.ndarray,
    k: int,
    thetas: np.ndarray,
    use_shots: bool = False,
    shots: int = 2048,
    seed: int = 42,
    symmetric: bool = False
) -> np.ndarray:
    nA, nB = len(XA), len(XB)
    K = np.zeros((nA, nB), dtype=np.float64)

    if symmetric:
        for i in tqdm(range(nA), desc="Kernel(train, symmetric)"):
            for j in range(i, nB):
                if use_shots:
                    val = kernel_entry_shots(XA[i], XB[j], k, thetas, shots=shots, seed=seed)
                else:
                    val = kernel_entry_exact(XA[i], XB[j], k, thetas)
                K[i, j] = val
                K[j, i] = val
    else:
        for i in tqdm(range(nA), desc="Kernel(query, train)"):
            for j in range(nB):
                if use_shots:
                    K[i, j] = kernel_entry_shots(XA[i], XB[j], k, thetas, shots=shots, seed=seed)
                else:
                    K[i, j] = kernel_entry_exact(XA[i], XB[j], k, thetas)

    return K

# =========================
# Metrics
# =========================
def compute_metrics(y_true, y_pred, y_score) -> Dict[str, float]:
    """
    二分类指标。

    对 Dataset7：
        0 = benign
        1 = malignant

    因此：
        sensitivity = malignant recall
        specificity = benign recall
    """
    acc = accuracy_score(y_true, y_pred)

    # 类别极不平衡时比 accuracy 更重要
    bal_acc = balanced_accuracy_score(y_true, y_pred)

    # AUC 需要 y_true 同时包含 0 和 1
    if len(np.unique(y_true)) == 2:
        try:
            auc = roc_auc_score(y_true, y_score)
        except Exception:
            auc = float("nan")
    else:
        auc = float("nan")

    pre = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)  # sensitivity for positive class
    f1 = f1_score(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    if cm.shape != (2, 2):
        tn, fp, fn, tp = 0, 0, 0, 0
    else:
        tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn + 1e-12)
    specificity = tn / (tn + fp + 1e-12)

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "auc": float(auc),
        "precision": float(pre),
        "recall": float(rec),
        "f1": float(f1),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

def print_metrics(title: str, metrics: Dict[str, float]):
    print(f"\n[{title}]")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k:20s}: {v:.4f}")
        else:
            print(f"{k:20s}: {v}")

def parse_class_weight(value: str) -> Optional[str]:
    """
    解析命令行中的 class_weight。

    支持：
        balanced
        none
    """
    value = str(value).strip().lower()

    if value in ["balanced", "balance"]:
        return "balanced"

    if value in ["none", "null", "false", "0", "no"]:
        return None

    raise ValueError(
        f"不支持的 class_weight={value}，请选择 balanced 或 none。"
    )

# =========================
# Run
# =========================
def run_experiment(cfg: QSVMConfig):
    np.random.seed(cfg.seed)

    # 读取预处理数据
    data_dir = Path(cfg.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_processed_dataset(data_dir)

    print(f"[INFO] Data dir: {data_dir}")
    print(f"[INFO] Train/Val/Test = {len(X_train)}/{len(X_val)}/{len(X_test)}")
    print(f"[INFO] n_qubits={cfg.n_qubits}, k={cfg.k_reupload}, use_shots={cfg.use_shots}")
    print(f"[INFO] C_svm={cfg.C_svm}, class_weight={cfg.class_weight}")

    # 固定随机参数（feature map中的变分参数）
    rng = np.random.default_rng(cfg.seed)
    thetas = rng.normal(loc=0.0, scale=0.2, size=(cfg.k_reupload, 4, 2))

    # 计算核矩阵
    t0 = time.time()
    K_train = compute_kernel_matrix(
        X_train, X_train,
        k=cfg.k_reupload, thetas=thetas,
        use_shots=cfg.use_shots, shots=cfg.shots, seed=cfg.seed,
        symmetric=True
    )
    K_val = compute_kernel_matrix(
        X_val, X_train,
        k=cfg.k_reupload, thetas=thetas,
        use_shots=cfg.use_shots, shots=cfg.shots, seed=cfg.seed,
        symmetric=False
    )
    K_test = compute_kernel_matrix(
        X_test, X_train,
        k=cfg.k_reupload, thetas=thetas,
        use_shots=cfg.use_shots, shots=cfg.shots, seed=cfg.seed,
        symmetric=False
    )
    kernel_time = time.time() - t0
    print(f"[INFO] Kernel computation time: {kernel_time:.2f}s")

    print("[INFO] Kernel matrix shapes:")
    print(f"  K_train: {K_train.shape}")
    print(f"  K_val  : {K_val.shape}")
    print(f"  K_test : {K_test.shape}")

    # 训练SVM
    clf = SVC(
        kernel="precomputed",
        C=cfg.C_svm,
        probability=True,
        random_state=cfg.seed,
        class_weight=cfg.class_weight
    )
    clf.fit(K_train, y_train)

    # 训练集评估，便于观察是否过拟合
    y_train_pred = clf.predict(K_train)
    y_train_score = clf.predict_proba(K_train)[:, 1]
    train_metrics = compute_metrics(y_train, y_train_pred, y_train_score)

    # 验证
    y_val_pred = clf.predict(K_val)
    y_val_score = clf.predict_proba(K_val)[:, 1]
    val_metrics = compute_metrics(y_val, y_val_pred, y_val_score)

    # 测试
    y_test_pred = clf.predict(K_test)
    y_test_score = clf.predict_proba(K_test)[:, 1]
    test_metrics = compute_metrics(y_test, y_test_pred, y_test_score)

    print_metrics("TRAIN METRICS", train_metrics)
    print_metrics("VAL METRICS", val_metrics)
    print_metrics("TEST METRICS", test_metrics)

    print("\n[INFO] Confusion matrix format:")
    print("  [[TN, FP],")
    print("   [FN, TP]]")
    print("  For Dataset7: 0=benign, 1=malignant")

    # 保存结果
    out_dir = PROJECT_ROOT / cfg.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    dataset_name = data_dir.name
    cw_name = "balanced" if cfg.class_weight == "balanced" else "none"
    exp_name = (
        f"{dataset_name}_qsvm_k{cfg.k_reupload}_"
        f"{'shots' if cfg.use_shots else 'exact'}_"
        f"C{cfg.C_svm}_cw_{cw_name}_{stamp}"
    )

    np.save(out_dir / f"{exp_name}_K_train.npy", K_train)
    np.save(out_dir / f"{exp_name}_K_val.npy", K_val)
    np.save(out_dir / f"{exp_name}_K_test.npy", K_test)

    summary = {
        "config": asdict(cfg),
        "data_dir": str(data_dir),
        "kernel_time_sec": kernel_time,
        "kernel_shapes": {
            "K_train": list(K_train.shape),
            "K_val": list(K_val.shape),
            "K_test": list(K_test.shape),
        },
        "label_definition": {
            "0": "benign_or_class0",
            "1": "malignant_or_class1",
            "positive_class": "1"
        },
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics
    }

    with open(out_dir / f"{exp_name}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n[INFO] Saved results to: {out_dir}")
    print(f"[INFO] Experiment name: {exp_name}")

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data_dir",
        type=str,
        default=str(UCI_PROC_DIR),
        help=(
            "Processed dataset directory containing train.npz, val.npz, test.npz. "
            "For Dataset7, use: data/processed/dataset7/cnn_pca8_patient"
        )
    )

    parser.add_argument("--k", type=int, default=1, choices=[1, 2], help="re-uploading times")
    parser.add_argument("--use_shots", action="store_true", help="use shot-based simulator")
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--C", type=float, default=1.0, help="SVM C")

    parser.add_argument(
        "--class_weight",
        type=str,
        default="none",
        choices=["balanced", "none"],
        help=(
            "SVM class_weight. "
            "For imbalanced Dataset7, balanced is recommended. "
            "For reproducing original UCI behavior, use none."
        )
    )

    parser.add_argument(
        "--results_dir",
        type=str,
        default="results/qsvm",
        help="Directory for saving QSVM results."
    )

    args = parser.parse_args()

    cfg = QSVMConfig(
        seed=args.seed,
        k_reupload=args.k,
        use_shots=args.use_shots,
        shots=args.shots,
        C_svm=args.C,
        data_dir=args.data_dir,
        class_weight=parse_class_weight(args.class_weight),
        results_dir=args.results_dir
    )

    run_experiment(cfg)

if __name__ == "__main__":
    main()
