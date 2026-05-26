import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from sklearn.svm import SVC

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.paths import PROJECT_ROOT
from src.train.multiclass3_common import (
    compute_kernel_diagnostics,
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
class StandardMulticlassQSVMConfig:
    feature_npz: str = "data/processed/dataset7/cnn_pca8_patient/patient_cnn512_features.npz"
    label_xlsx: str = "data/raw/dataset7_breast_ultrasound/labels.xlsx"
    levels: str = "2,3,4"
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    feature_map: str = "zz"
    reps: int = 1
    use_shots: bool = False
    shots: int = 2048
    C_svm: float = 1.0
    class_weight: Optional[str] = "balanced"
    results_dir: str = "results/std_qsvm_multiclass3"


def build_feature_map(feature_map_name: str, feature_dimension: int, reps: int):
    if feature_map_name != "zz":
        raise ValueError(f"Unsupported feature_map={feature_map_name}. Only 'zz' is supported.")
    return ZZFeatureMap(feature_dimension=feature_dimension, reps=reps, entanglement="linear")


def build_feature_map_circuit(feature_map: ZZFeatureMap, x: np.ndarray) -> QuantumCircuit:
    return feature_map.assign_parameters(np.asarray(x, dtype=np.float64), inplace=False)


def build_state_matrix(feature_map: ZZFeatureMap, X: np.ndarray) -> np.ndarray:
    states = []
    for x in X:
        circuit = build_feature_map_circuit(feature_map, x)
        states.append(Statevector.from_instruction(circuit).data)
    return np.asarray(states, dtype=np.complex128)


def compute_exact_kernel_matrix_from_states(
    states_a: np.ndarray,
    states_b: np.ndarray,
) -> np.ndarray:
    overlaps = states_a @ states_b.conj().T
    return np.abs(overlaps) ** 2


def kernel_entry_shots(
    circuit_i: QuantumCircuit,
    circuit_j: QuantumCircuit,
    shots: int,
    seed: int,
) -> float:
    num_qubits = circuit_i.num_qubits
    qc = QuantumCircuit(num_qubits, num_qubits)
    qc.compose(circuit_i, inplace=True)
    qc.compose(circuit_j.inverse(), inplace=True)
    qc.measure(range(num_qubits), range(num_qubits))

    sim = AerSimulator(seed_simulator=seed)
    result = sim.run(qc, shots=shots).result()
    counts = result.get_counts()
    bitstring = "0" * num_qubits
    return float(counts.get(bitstring, 0) / shots)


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


def run_experiment(cfg: StandardMulticlassQSVMConfig):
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
    print("[INFO] Dataset7 multiclass standard QSVM")
    print("=" * 80)
    print(f"[INFO] Feature NPZ : {feature_npz}")
    print(f"[INFO] Label xlsx   : {label_xlsx}")
    print(f"[INFO] Levels      : {levels}")
    print(f"[INFO] Feature map : {cfg.feature_map}")
    print(f"[INFO] Reps        : {cfg.reps}")
    print(f"[INFO] Use shots   : {cfg.use_shots}")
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

    if artifacts.X_train.shape[1] != 8:
        raise ValueError(
            f"Standard QSVM expects PCA(8) features, got shape {artifacts.X_train.shape}."
        )

    feature_map = build_feature_map(cfg.feature_map, feature_dimension=artifacts.X_train.shape[1], reps=cfg.reps)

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
    clf.fit(K_train, y_train)

    y_train_pred = clf.predict(K_train)
    y_val_pred = clf.predict(K_val)
    y_test_pred = clf.predict(K_test)

    y_train_proba = clf.predict_proba(K_train)
    y_val_proba = clf.predict_proba(K_val)
    y_test_proba = clf.predict_proba(K_test)

    train_metrics = compute_multiclass_metrics(y_train, y_train_pred, levels)
    val_metrics = compute_multiclass_metrics(y_val, y_val_pred, levels)
    test_metrics = compute_multiclass_metrics(y_test, y_test_pred, levels)

    print("[INFO] Train metrics:", json.dumps(train_metrics, ensure_ascii=False))
    print("[INFO] Val metrics  :", json.dumps(val_metrics, ensure_ascii=False))
    print("[INFO] Test metrics :", json.dumps(test_metrics, ensure_ascii=False))
    print("[INFO] Kernel diagnostics:", json.dumps(kernel_diagnostics, ensure_ascii=False))

    mode_name = "shots" if cfg.use_shots else "exact"
    cw_name = "balanced" if cfg.class_weight == "balanced" else "none"
    run_name = f"dataset7_{'-'.join(label_names[level] for level in levels)}_stdqsvm_{cfg.feature_map}_{mode_name}_reps{cfg.reps}_C{cfg.C_svm}_cw_{cw_name}"
    run_dir = make_run_dir(Path(cfg.results_dir), run_name)

    np.save(run_dir / "K_train.npy", K_train)
    np.save(run_dir / "K_val.npy", K_val)
    np.save(run_dir / "K_test.npy", K_test)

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
            "K_train": project_relative(run_dir / "K_train.npy"),
            "K_val": project_relative(run_dir / "K_val.npy"),
            "K_test": project_relative(run_dir / "K_test.npy"),
            "train_predictions": project_relative(train_pred_path),
            "val_predictions": project_relative(val_pred_path),
            "test_predictions": project_relative(test_pred_path),
        },
        extra={
            "model_family": "std_qsvm_multiclass3",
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
        description="Train Dataset7 patient-level L2/L3/L4 multiclass standard QSVM baseline."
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
        "--feature_map",
        type=str,
        default="zz",
        choices=["zz"],
        help="Quantum feature map baseline.",
    )
    parser.add_argument("--reps", type=int, default=1, help="Feature map repetition count.")
    parser.add_argument("--use_shots", action="store_true", help="Use shot-based simulator.")
    parser.add_argument("--shots", type=int, default=2048, help="Number of shots when enabled.")
    parser.add_argument("--C", type=float, default=1.0, help="SVM C.")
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
        default="results/std_qsvm_multiclass3",
        help="Directory for multiclass standard QSVM results.",
    )

    args = parser.parse_args()
    cfg = StandardMulticlassQSVMConfig(
        feature_npz=args.feature_npz,
        label_xlsx=args.label_xlsx,
        levels=args.levels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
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
