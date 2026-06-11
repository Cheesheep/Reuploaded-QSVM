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
        "--data_dir",
        args.data_dir,
        "--seed",
        str(seed),
        "--subset_seed",
        str(args.subset_seed),
        "--max_train_samples",
        str(args.max_train_samples),
        "--max_val_samples",
        str(args.max_val_samples),
        "--max_test_samples",
        str(args.max_test_samples),
        "--class_weight",
        args.class_weight,
    ]

    return [
        {
            "model_name": "linear_svm",
            "results_dir": PROJECT_ROOT / "results" / "medmnist" / "baseline_svm",
            "command": [
                sys.executable,
                "src/train/train_baseline_svm_medmnist.py",
                *common,
                "--kernel",
                "linear",
                "--C",
                str(args.C_linear),
                "--gamma",
                "scale",
                "--results_dir",
                "results/medmnist/baseline_svm",
            ],
        },
        {
            "model_name": "rbf_svm",
            "results_dir": PROJECT_ROOT / "results" / "medmnist" / "baseline_svm",
            "command": [
                sys.executable,
                "src/train/train_baseline_svm_medmnist.py",
                *common,
                "--kernel",
                "rbf",
                "--C",
                str(args.C_rbf),
                "--gamma",
                args.gamma_rbf,
                "--results_dir",
                "results/medmnist/baseline_svm",
            ],
        },
        {
            "model_name": "std_qsvm",
            "results_dir": PROJECT_ROOT / "results" / "medmnist" / "std_qsvm",
            "command": [
                sys.executable,
                "src/train/train_stdqsvm_medmnist.py",
                *common,
                "--feature_map",
                "zz",
                "--reps",
                str(args.reps),
                "--C",
                str(args.C_qsvm),
                "--results_dir",
                "results/medmnist/std_qsvm",
            ],
        },
        {
            "model_name": "reqsvm",
            "results_dir": PROJECT_ROOT / "results" / "medmnist" / "reqsvm",
            "command": [
                sys.executable,
                "src/train/train_reqsvm_medmnist.py",
                *common,
                "--k",
                str(args.k_reupload),
                "--C",
                str(args.C_qsvm),
                "--results_dir",
                "results/medmnist/reqsvm",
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
        test_accuracy = [r["test_metrics"]["accuracy"] for r in model_records]
        test_balanced_acc = [r["test_metrics"]["balanced_accuracy"] for r in model_records]
        test_macro_f1 = [r["test_metrics"]["macro_f1"] for r in model_records]
        test_weighted_f1 = [r["test_metrics"]["weighted_f1"] for r in model_records]

        per_class_labels = sorted(
            model_records[0]["test_metrics"]["per_class_recall"].keys(),
            key=int,
        )
        per_class_summary = {}
        for label in per_class_labels:
            values = [r["test_metrics"]["per_class_recall"][label] for r in model_records]
            per_class_summary[label] = summarize_metric(values)

        best_record = max(model_records, key=lambda item: item["test_metrics"]["balanced_accuracy"])
        aggregated[model_name] = {
            "num_runs": len(model_records),
            "test_accuracy": summarize_metric(test_accuracy),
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


def write_per_seed_csv(path: Path, records: List[Dict[str, Any]], label_names: Dict[str, str]):
    recall_fields = [f"per_class_recall_{label}" for label in sorted(label_names.keys(), key=int)]
    fieldnames = [
        "model_name",
        "seed",
        "run_dir",
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        *recall_fields,
    ]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            row = {
                "model_name": record["model_name"],
                "seed": record["seed"],
                "run_dir": record["run_dir"],
                "accuracy": record["test_metrics"]["accuracy"],
                "balanced_accuracy": record["test_metrics"]["balanced_accuracy"],
                "macro_f1": record["test_metrics"]["macro_f1"],
                "weighted_f1": record["test_metrics"]["weighted_f1"],
            }
            for label in sorted(label_names.keys(), key=int):
                row[f"per_class_recall_{label}"] = record["test_metrics"]["per_class_recall"].get(label)
            writer.writerow(row)


def write_aggregate_csv(path: Path, aggregate: Dict[str, Any], label_names: Dict[str, str]):
    recall_fields = []
    for label in sorted(label_names.keys(), key=int):
        recall_fields.extend([f"recall_{label}_mean", f"recall_{label}_std"])

    fieldnames = [
        "model_name",
        "accuracy_mean",
        "accuracy_std",
        "balanced_accuracy_mean",
        "balanced_accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
        "weighted_f1_mean",
        "weighted_f1_std",
        *recall_fields,
        "best_seed",
        "best_run_dir",
    ]

    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, item in aggregate.items():
            row = {
                "model_name": model_name,
                "accuracy_mean": item["test_accuracy"]["mean"],
                "accuracy_std": item["test_accuracy"]["std"],
                "balanced_accuracy_mean": item["test_balanced_accuracy"]["mean"],
                "balanced_accuracy_std": item["test_balanced_accuracy"]["std"],
                "macro_f1_mean": item["test_macro_f1"]["mean"],
                "macro_f1_std": item["test_macro_f1"]["std"],
                "weighted_f1_mean": item["test_weighted_f1"]["mean"],
                "weighted_f1_std": item["test_weighted_f1"]["std"],
                "best_seed": item["best_run"]["seed"],
                "best_run_dir": item["best_run"]["run_dir"],
            }
            for label in sorted(label_names.keys(), key=int):
                row[f"recall_{label}_mean"] = item["test_per_class_recall"][label]["mean"]
                row[f"recall_{label}_std"] = item["test_per_class_recall"][label]["std"]
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Run MedMNIST baseline comparisons across multiple seeds."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="dermamnist",
        help="Dataset name, used only for naming aggregate outputs.",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/processed/medmnist/dermamnist/resnet18_size224",
    )
    parser.add_argument("--subset_seed", type=int, default=42)
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--class_weight", type=str, default="balanced", choices=["balanced", "none"])
    parser.add_argument("--max_train_samples", type=int, default=384)
    parser.add_argument("--max_val_samples", type=int, default=96)
    parser.add_argument("--max_test_samples", type=int, default=192)
    parser.add_argument("--C_linear", type=float, default=1.0)
    parser.add_argument("--C_rbf", type=float, default=1.0)
    parser.add_argument("--gamma_rbf", type=str, default="scale")
    parser.add_argument("--C_qsvm", type=float, default=1.0)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--k_reupload", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument(
        "--summary_dir",
        type=str,
        default="results/medmnist/summary",
    )
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / args.data_dir
    dataset_info = load_summary(data_dir / "dataset_info.json")
    seeds = parse_seeds(args.seeds)

    output_root = PROJECT_ROOT / args.summary_dir
    output_root.mkdir(parents=True, exist_ok=True)
    output_dir = output_root / (
        f"{args.dataset}_size{dataset_info['size']}_baselines_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    records: List[Dict[str, Any]] = []
    for seed in seeds:
        print("=" * 80)
        print(f"[INFO] Running MedMNIST baselines for seed={seed}")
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
                    "summary_path": str((run_dir / "summary.json").relative_to(PROJECT_ROOT)),
                    "test_metrics": summary["test_metrics"],
                    "val_metrics": summary["val_metrics"],
                }
            )

    aggregate = aggregate_records(records)
    payload = {
        "config": {
            "dataset": args.dataset,
            "data_dir": args.data_dir,
            "subset_seed": args.subset_seed,
            "seeds": seeds,
            "class_weight": args.class_weight,
            "max_train_samples": args.max_train_samples,
            "max_val_samples": args.max_val_samples,
            "max_test_samples": args.max_test_samples,
            "C_linear": args.C_linear,
            "C_rbf": args.C_rbf,
            "gamma_rbf": args.gamma_rbf,
            "C_qsvm": args.C_qsvm,
            "reps": args.reps,
            "k_reupload": args.k_reupload,
        },
        "dataset_info": {
            "dataset_name": dataset_info["dataset_name"],
            "size": dataset_info["size"],
            "resize_to": dataset_info.get("resize_to", dataset_info["size"]),
            "label_map": dataset_info["label_map"],
            "official_counts": dataset_info["official_counts"],
        },
        "aggregate_test_metrics": aggregate,
        "per_seed_runs": records,
    }

    summary_json_path = output_dir / "aggregate_summary.json"
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    label_names = dataset_info["label_map"]
    write_per_seed_csv(output_dir / "per_seed_results.csv", records, label_names)
    write_aggregate_csv(output_dir / "aggregate_test_metrics.csv", aggregate, label_names)

    print(f"[INFO] Aggregate summary saved to: {summary_json_path}")


if __name__ == "__main__":
    main()
