import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from sklearn.svm import SVC

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import MEDMNIST_PROC_DIR, MEDMNIST_RESULTS_DIR, PROJECT_ROOT
from src.train.medmnist_common import (
    build_subset_dataset,
    compute_kernel_diagnostics,
    compute_multiclass_metrics,
    fit_train_only_preprocessing,
    load_medmnist_feature_dataset,
    make_run_dir,
    print_class_distribution,
    project_relative,
    save_json,
    save_split_predictions,
    summarize_medmnist_run,
)
from src.train.train_qsvm import parse_class_weight


@dataclass
class StandardMedMNISTQSVMConfig:
    data_dir: str = str(MEDMNIST_PROC_DIR / "dermamnist" / "resnet18_size224")
    seed: int = 42
    subset_seed: int = 42
    max_train_samples: Optional[int] = 384
    max_val_samples: Optional[int] = 96
    max_test_samples: Optional[int] = 192
    feature_map: str = "zz"
    reps: int = 1
    use_shots: bool = False
    shots: int = 2048
    C_svm: float = 1.0
    class_weight: Optional[str] = "balanced"
    results_dir: str = str(MEDMNIST_RESULTS_DIR / "std_qsvm")


def build_feature_map(feature_map_name: str, feature_dimension: int, reps: int):
    if feature_map_name != "zz":
        raise ValueError(f"Unsupported feature_map={feature_map_name}. Only 'zz' is supported.")
    return ZZFeatureMap(feature_dimension=feature_dimension, reps=reps, entanglement="linear")


def build_feature_map_circuit(feature_map: ZZFeatureMap, x: np.ndarray) -> QuantumCircuit:
    return feature_map.assign_parameters(np.asarray(x, dtype=np.float64), inplace=False)


def build_state_matrix(feature_map: ZZFeatureMap, X: np.ndarray) -> np.ndarray:
    states = []
    for x in X:
        states.append(Statevector.from_instruction(build_feature_map_circuit(feature_map, x)).data)
    return np.asarray(states, dtype=np.complex128)


def compute_exact_kernel_matrix_from_states(states_a: np.ndarray, states_b: np.ndarray) -> np.ndarray:
    overlaps = states_a @ states_b.conj().T
    return np.abs(overlaps) ** 2


def kernel_entry_shots(circuit_i: QuantumCircuit, circuit_j: QuantumCircuit, shots: int, seed: int) -> float:
    num_qubits = circuit_i.num_qubits
    qc = QuantumCircuit(num_qubits, num_qubits)
    qc.compose(circuit_i, inplace=True)
    qc.compose(circuit_j.inverse(), inplace=True)
    qc.measure(range(num_qubits), range(num_qubits))

    sim = AerSimulator(seed_simulator=seed)
    result = sim.run(qc, shots=shots).result()
    counts = result.get_counts()
    return float(counts.get("0" * num_qubits, 0) / shots)


def compute_shot_kernel_matrix(
    feature_map: ZZFeatureMap,
    XA: np.ndarray,
    XB: np.ndarray,
    shots: int,
    seed: int,
    symmetric: bool,
) -> np.ndarray:
    circuits_a = [build_feature_map_circuit(feature_map, x) for x in XA]
    circuits_b = circuits_a if symmetric else [build_feature_map_circuit(feature_map, x) for x in XB]

    K = np.zeros((len(XA), len(XB)), dtype=np.float64)
    if symmetric:
        for i, circuit_i in enumerate(circuits_a):
            for j in range(i, len(circuits_b)):
                value = kernel_entry_shots(circuit_i, circuits_b[j], shots=shots, seed=seed)
                K[i, j] = value
                K[j, i] = value
    else:
        for i, circuit_i in enumerate(circuits_a):
            for j, circuit_j in enumerate(circuits_b):
                K[i, j] = kernel_entry_shots(circuit_i, circuit_j, shots=shots, seed=seed)
    return K


def run_experiment(cfg: StandardMedMNISTQSVMConfig):
    data_dir = Path(cfg.data_dir)
    dataset = load_medmnist_feature_dataset(data_dir)
    label_names = dataset.label_map
    labels = sorted(label_names.keys())

    print("=" * 80)
    print("[INFO] MedMNIST standard QSVM")
    print("=" * 80)
    print(f"[INFO] Data dir      : {data_dir}")
    print(f"[INFO] Dataset       : {dataset.dataset_name}")
    print(f"[INFO] Size          : {dataset.size}")
    print(f"[INFO] Feature map   : {cfg.feature_map}")
    print(f"[INFO] Reps          : {cfg.reps}")
    print(f"[INFO] Use shots     : {cfg.use_shots}")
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

    feature_map = build_feature_map(
        cfg.feature_map,
        feature_dimension=artifacts.X_train.shape[1],
        reps=cfg.reps,
    )

    t0 = time.time()
    if cfg.use_shots:
        K_train = compute_shot_kernel_matrix(
            feature_map,
            artifacts.X_train,
            artifacts.X_train,
            shots=cfg.shots,
            seed=cfg.seed,
            symmetric=True,
        )
        K_val = compute_shot_kernel_matrix(
            feature_map,
            artifacts.X_val,
            artifacts.X_train,
            shots=cfg.shots,
            seed=cfg.seed,
            symmetric=False,
        )
        K_test = compute_shot_kernel_matrix(
            feature_map,
            artifacts.X_test,
            artifacts.X_train,
            shots=cfg.shots,
            seed=cfg.seed,
            symmetric=False,
        )
    else:
        train_states = build_state_matrix(feature_map, artifacts.X_train)
        val_states = build_state_matrix(feature_map, artifacts.X_val)
        test_states = build_state_matrix(feature_map, artifacts.X_test)
        K_train = compute_exact_kernel_matrix_from_states(train_states, train_states)
        K_val = compute_exact_kernel_matrix_from_states(val_states, train_states)
        K_test = compute_exact_kernel_matrix_from_states(test_states, train_states)
    kernel_time = time.time() - t0
    kernel_diagnostics = compute_kernel_diagnostics(K_train)

    clf = SVC(
        kernel="precomputed",
        C=cfg.C_svm,
        probability=True,
        random_state=cfg.seed,
        class_weight=cfg.class_weight,
    )
    clf.fit(K_train, train_split.y)

    y_train_pred = clf.predict(K_train)
    y_val_pred = clf.predict(K_val)
    y_test_pred = clf.predict(K_test)

    y_train_proba = clf.predict_proba(K_train)
    y_val_proba = clf.predict_proba(K_val)
    y_test_proba = clf.predict_proba(K_test)

    train_metrics = compute_multiclass_metrics(train_split.y, y_train_pred, labels)
    val_metrics = compute_multiclass_metrics(val_split.y, y_val_pred, labels)
    test_metrics = compute_multiclass_metrics(test_split.y, y_test_pred, labels)

    print("[INFO] Train metrics:", json.dumps(train_metrics, ensure_ascii=False))
    print("[INFO] Val metrics  :", json.dumps(val_metrics, ensure_ascii=False))
    print("[INFO] Test metrics :", json.dumps(test_metrics, ensure_ascii=False))
    print("[INFO] Kernel diagnostics:", json.dumps(kernel_diagnostics, ensure_ascii=False))

    mode_name = "shots" if cfg.use_shots else "exact"
    cw_name = "balanced" if cfg.class_weight == "balanced" else "none"
    run_name = (
        f"{dataset.dataset_name}_size{dataset.size}_stdqsvm_{cfg.feature_map}_{mode_name}_"
        f"reps{cfg.reps}_C{cfg.C_svm}_cw_{cw_name}_t{len(train_split.y)}_v{len(val_split.y)}_te{len(test_split.y)}"
    )
    run_dir = make_run_dir(Path(cfg.results_dir), run_name)

    np.save(run_dir / "K_train.npy", K_train)
    np.save(run_dir / "K_val.npy", K_val)
    np.save(run_dir / "K_test.npy", K_test)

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
            "K_train": project_relative(run_dir / "K_train.npy"),
            "K_val": project_relative(run_dir / "K_val.npy"),
            "K_test": project_relative(run_dir / "K_test.npy"),
            "train_predictions": project_relative(train_pred_path),
            "val_predictions": project_relative(val_pred_path),
            "test_predictions": project_relative(test_pred_path),
        },
        extra={
            "model_family": "medmnist_std_qsvm",
            "kernel_time_sec": float(kernel_time),
            "kernel_diagnostics": kernel_diagnostics,
            "kernel_shapes": {
                "K_train": list(K_train.shape),
                "K_val": list(K_val.shape),
                "K_test": list(K_test.shape),
            },
            "quantum_feature_map": {
                "name": "ZZFeatureMap",
                "feature_map": cfg.feature_map,
                "feature_dimension": int(artifacts.X_train.shape[1]),
                "n_qubits": int(artifacts.X_train.shape[1]),
                "reps": int(cfg.reps),
                "entanglement": "linear",
                "use_shots": bool(cfg.use_shots),
                "shots": int(cfg.shots),
            },
        },
    )

    summary_path = run_dir / "summary.json"
    save_json(summary_path, summary)

    print(f"[INFO] Saved run dir: {run_dir}")
    print(f"[INFO] Summary path : {summary_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train MedMNIST standard QSVM on split-wise CNN features."
    )
    parser.add_argument("--data_dir", type=str, default=str(MEDMNIST_PROC_DIR / "dermamnist" / "resnet18_size224"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset_seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=384)
    parser.add_argument("--max_val_samples", type=int, default=96)
    parser.add_argument("--max_test_samples", type=int, default=192)
    parser.add_argument("--feature_map", type=str, default="zz", choices=["zz"])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--use_shots", action="store_true")
    parser.add_argument("--shots", type=int, default=2048)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument(
        "--class_weight",
        type=str,
        default="balanced",
        choices=["balanced", "none"],
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=str(MEDMNIST_RESULTS_DIR / "std_qsvm"),
    )

    args = parser.parse_args()
    cfg = StandardMedMNISTQSVMConfig(
        data_dir=args.data_dir,
        seed=args.seed,
        subset_seed=args.subset_seed,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        max_test_samples=args.max_test_samples,
        feature_map=args.feature_map,
        reps=args.reps,
        use_shots=args.use_shots,
        shots=args.shots,
        C_svm=args.C,
        class_weight=parse_class_weight(args.class_weight),
        results_dir=args.results_dir,
    )
    run_experiment(cfg)


if __name__ == "__main__":
    main()
