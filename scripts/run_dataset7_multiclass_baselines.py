import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_seeds(seed_text: str) -> List[int]:
    seeds = []
    for token in str(seed_text).split(","):
        token = token.strip()
        if token:
            seeds.append(int(token))
    if not seeds:
        raise ValueError("At least one seed is required.")
    return seeds


def list_run_dirs(results_dir: Path) -> set[str]:
    if not results_dir.exists():
        return set()
    return {p.name for p in results_dir.iterdir() if p.is_dir()}


def find_new_run_dir(results_dir: Path, before: set[str]) -> Path:
    after = [p for p in results_dir.iterdir() if p.is_dir() and p.name not in before]
    if len(after) != 1:
        raise RuntimeError(
            f"Expected exactly one new run directory in {results_dir}, got {[p.name for p in after]}"
        )
    return after[0]


def run_model(command: List[str], results_dir: Path) -> Path:
    before = list_run_dirs(results_dir)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return find_new_run_dir(results_dir, before)


def build_model_commands(args, seed: int) -> List[Dict[str, Any]]:
    common = [
        "--feature_npz", args.feature_npz,
        "--label_xlsx", args.label_xlsx,
        "--levels", args.levels,
        "--train_ratio", str(args.train_ratio),
        "--val_ratio", str(args.val_ratio),
        "--test_ratio", str(args.test_ratio),
        "--seed", str(seed),
        "--class_weight", args.class_weight,
    ]

    return [
        {
            "model_name": "linear_svm",
            "results_dir": PROJECT_ROOT / "results" / "baseline_svm_multiclass3",
            "command": [
                sys.executable,
                "src/train/train_baseline_svm_multiclass3.py",
                *common,
                "--kernel", "linear",
                "--C", str(args.C_linear),
                "--gamma", "scale",
                "--results_dir", "results/baseline_svm_multiclass3",
            ],
        },
        {
            "model_name": "rbf_svm",
            "results_dir": PROJECT_ROOT / "results" / "baseline_svm_multiclass3",
            "command": [
                sys.executable,
                "src/train/train_baseline_svm_multiclass3.py",
                *common,
                "--kernel", "rbf",
                "--C", str(args.C_rbf),
                "--gamma", args.gamma_rbf,
                "--results_dir", "results/baseline_svm_multiclass3",
            ],
        },
        {
            "model_name": "std_qsvm",
            "results_dir": PROJECT_ROOT / "results" / "std_qsvm_multiclass3",
            "command": [
                sys.executable,
                "src/train/train_stdqsvm_multiclass3.py",
                *common,
                "--feature_map", "zz",
                "--reps", str(args.reps),
                "--C", str(args.C_qsvm),
                "--results_dir", "results/std_qsvm_multiclass3",
            ],
        },
        {
            "model_name": "reqsvm",
            "results_dir": PROJECT_ROOT / "results" / "qsvm_multiclass3",
            "command": [
                sys.executable,
                "src/train/train_reqsvm_multiclass3.py",
                *common,
                "--k", str(args.k_reupload),
                "--C", str(args.C_qsvm),
                "--results_dir", "results/qsvm_multiclass3",
            ],
        },
    ]


def load_summary(summary_path: Path) -> Dict[str, Any]:
    with open(summary_path, "r", encoding="utf-8") as f:
        return json.load(f)


def summarize_metric(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan")}
    return {
        "mean": float(mean(values)),
        "std": float(pstdev(values)) if len(values) > 1 else 0.0,
    }


def aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["model_name"], []).append(record)

    aggregated = {}
    for model_name, model_records in grouped.items():
        test_balanced_acc = [r["test_metrics"]["balanced_accuracy"] for r in model_records]
        test_macro_f1 = [r["test_metrics"]["macro_f1"] for r in model_records]
        test_weighted_f1 = [r["test_metrics"]["weighted_f1"] for r in model_records]

        per_class_levels = sorted(model_records[0]["test_metrics"]["per_class_recall"].keys(), key=int)
        per_class_summary = {}
        for level in per_class_levels:
            values = [r["test_metrics"]["per_class_recall"][level] for r in model_records]
            per_class_summary[level] = summarize_metric(values)

        best_record = max(model_records, key=lambda item: item["test_metrics"]["balanced_accuracy"])

        aggregated[model_name] = {
            "num_runs": len(model_records),
            "test_balanced_accuracy": summarize_metric(test_balanced_acc),
            "test_macro_f1": summarize_metric(test_macro_f1),
            "test_weighted_f1": summarize_metric(test_weighted_f1),
            "test_per_class_recall": per_class_summary,
            "best_run": {
                "seed": best_record["seed"],
                "run_dir": best_record["run_dir"],
                "balanced_accuracy": best_record["test_metrics"]["balanced_accuracy"],
                "macro_f1": best_record["test_metrics"]["macro_f1"],
                "weighted_f1": best_record["test_metrics"]["weighted_f1"],
            },
        }

    return aggregated


def write_per_seed_csv(path: Path, records: List[Dict[str, Any]]):
    fieldnames = [
        "model_name",
        "seed",
        "run_dir",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "per_class_recall_L2",
        "per_class_recall_L3",
        "per_class_recall_L4",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            per_class = record["test_metrics"]["per_class_recall"]
            writer.writerow(
                {
                    "model_name": record["model_name"],
                    "seed": record["seed"],
                    "run_dir": record["run_dir"],
                    "balanced_accuracy": record["test_metrics"]["balanced_accuracy"],
                    "macro_f1": record["test_metrics"]["macro_f1"],
                    "weighted_f1": record["test_metrics"]["weighted_f1"],
                    "per_class_recall_L2": per_class.get("2"),
                    "per_class_recall_L3": per_class.get("3"),
                    "per_class_recall_L4": per_class.get("4"),
                }
            )


def write_aggregate_csv(path: Path, aggregate: Dict[str, Any]):
    fieldnames = [
        "model_name",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
        "weighted_f1_mean",
        "weighted_f1_std",
        "recall_L2_mean",
        "recall_L2_std",
        "recall_L3_mean",
        "recall_L3_std",
        "recall_L4_mean",
        "recall_L4_std",
        "best_seed",
        "best_run_dir",
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, item in aggregate.items():
            writer.writerow(
                {
                    "model_name": model_name,
                    "balanced_accuracy_mean": item["test_balanced_accuracy"]["mean"],
                    "balanced_accuracy_std": item["test_balanced_accuracy"]["std"],
                    "macro_f1_mean": item["test_macro_f1"]["mean"],
                    "macro_f1_std": item["test_macro_f1"]["std"],
                    "weighted_f1_mean": item["test_weighted_f1"]["mean"],
                    "weighted_f1_std": item["test_weighted_f1"]["std"],
                    "recall_L2_mean": item["test_per_class_recall"]["2"]["mean"],
                    "recall_L2_std": item["test_per_class_recall"]["2"]["std"],
                    "recall_L3_mean": item["test_per_class_recall"]["3"]["mean"],
                    "recall_L3_std": item["test_per_class_recall"]["3"]["std"],
                    "recall_L4_mean": item["test_per_class_recall"]["4"]["mean"],
                    "recall_L4_std": item["test_per_class_recall"]["4"]["std"],
                    "best_seed": item["best_run"]["seed"],
                    "best_run_dir": item["best_run"]["run_dir"],
                }
            )


def main():
    parser = argparse.ArgumentParser(
        description="Run Dataset7 L2/L3/L4 multiclass baseline comparisons across multiple seeds."
    )
    parser.add_argument(
        "--feature_npz",
        type=str,
        default="data/processed/dataset7/cnn_pca8_patient/patient_cnn512_features.npz",
    )
    parser.add_argument(
        "--label_xlsx",
        type=str,
        default="data/raw/dataset7_breast_ultrasound/labels.xlsx",
    )
    parser.add_argument("--levels", type=str, default="2,3,4")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--class_weight", type=str, default="balanced", choices=["balanced", "none"])
    parser.add_argument("--seeds", type=str, default="42,43,44,45,46")
    parser.add_argument("--C_linear", type=float, default=1.0)
    parser.add_argument("--C_rbf", type=float, default=1.0)
    parser.add_argument("--gamma_rbf", type=str, default="scale")
    parser.add_argument("--C_qsvm", type=float, default=1.0)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--k_reupload", type=int, default=1, choices=[1, 2])
    parser.add_argument(
        "--summary_dir",
        type=str,
        default="results/multiclass3_baseline_summary",
        help="Directory for aggregate outputs.",
    )
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    output_root = PROJECT_ROOT / args.summary_dir
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = output_root / f"dataset7_L2-L3-L4_baselines_{time.strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=False)

    records: List[Dict[str, Any]] = []
    for seed in seeds:
        print("=" * 80)
        print(f"[INFO] Running multiclass baselines for seed={seed}")
        print("=" * 80)
        for model_info in build_model_commands(args, seed):
            print(f"[INFO] Running {model_info['model_name']} ...")
            run_dir = run_model(model_info["command"], model_info["results_dir"])
            summary = load_summary(run_dir / "summary.json")
            records.append(
                {
                    "model_name": model_info["model_name"],
                    "seed": seed,
                    "run_dir": str(run_dir.relative_to(PROJECT_ROOT)),
                    "summary_path": str((run_dir / 'summary.json').relative_to(PROJECT_ROOT)),
                    "test_metrics": summary["test_metrics"],
                    "val_metrics": summary["val_metrics"],
                }
            )

    aggregate = aggregate_records(records)
    payload = {
        "config": {
            "feature_npz": args.feature_npz,
            "label_xlsx": args.label_xlsx,
            "levels": args.levels,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "test_ratio": args.test_ratio,
            "class_weight": args.class_weight,
            "seeds": seeds,
            "C_linear": args.C_linear,
            "C_rbf": args.C_rbf,
            "gamma_rbf": args.gamma_rbf,
            "C_qsvm": args.C_qsvm,
            "reps": args.reps,
            "k_reupload": args.k_reupload,
        },
        "aggregate_test_metrics": aggregate,
        "per_seed_runs": records,
    }

    summary_json_path = output_dir / "aggregate_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    write_per_seed_csv(output_dir / "per_seed_results.csv", records)
    write_aggregate_csv(output_dir / "aggregate_test_metrics.csv", aggregate)

    print(f"[INFO] Aggregate summary saved to: {summary_json_path}")


if __name__ == "__main__":
    main()
