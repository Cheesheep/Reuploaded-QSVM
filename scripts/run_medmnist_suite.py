import argparse
import csv
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common.paths import MEDMNIST_RESULTS_DIR, PROJECT_ROOT


MODEL_NAMES = ("linear_svm", "rbf_svm", "std_qsvm", "reqsvm")
SUMMARY_ROOT = MEDMNIST_RESULTS_DIR / "summary"

SUITE_CONFIG = {
    "seed": 42,
    "subset_seed": 42,
    "seeds": [42],
    "max_train_samples": 384,
    "max_val_samples": 96,
    "max_test_samples": 192,
    "class_weight": "balanced",
    "C_linear": 1.0,
    "C_rbf": 1.0,
    "gamma_rbf": "scale",
    "C_qsvm": 1.0,
    "reps": 1,
    "k_reupload": 1,
}


@dataclass(frozen=True)
class TargetSpec:
    target_id: str
    dataset_name: str
    raw_size: int
    resize_to: int
    data_dir: str
    preprocess_num_workers: int
    batch_size: int = 64


TARGET_SPECS: Dict[str, TargetSpec] = {
    "dermamnist_224": TargetSpec(
        target_id="dermamnist_224",
        dataset_name="dermamnist",
        raw_size=224,
        resize_to=224,
        data_dir="data/processed/medmnist/dermamnist/resnet18_size224",
        preprocess_num_workers=0,
    ),
    "bloodmnist_224": TargetSpec(
        target_id="bloodmnist_224",
        dataset_name="bloodmnist",
        raw_size=224,
        resize_to=224,
        data_dir="data/processed/medmnist/bloodmnist/resnet18_from224_to224",
        preprocess_num_workers=0,
    ),
    "organamnist_224": TargetSpec(
        target_id="organamnist_224",
        dataset_name="organamnist",
        raw_size=224,
        resize_to=224,
        data_dir="data/processed/medmnist/organamnist/resnet18_from224_to224",
        preprocess_num_workers=0,
    ),
    "octmnist_128": TargetSpec(
        target_id="octmnist_128",
        dataset_name="octmnist",
        raw_size=128,
        resize_to=224,
        data_dir="data/processed/medmnist/octmnist/resnet18_from128_to224",
        preprocess_num_workers=4,
    ),
    "octmnist_224": TargetSpec(
        target_id="octmnist_224",
        dataset_name="octmnist",
        raw_size=224,
        resize_to=224,
        data_dir="data/processed/medmnist/octmnist/resnet18_from224_to224",
        preprocess_num_workers=0,
    ),
    "pathmnist_64": TargetSpec(
        target_id="pathmnist_64",
        dataset_name="pathmnist",
        raw_size=64,
        resize_to=224,
        data_dir="data/processed/medmnist/pathmnist/resnet18_from64_to224",
        preprocess_num_workers=4,
    ),
    "pathmnist_224": TargetSpec(
        target_id="pathmnist_224",
        dataset_name="pathmnist",
        raw_size=224,
        resize_to=224,
        data_dir="data/processed/medmnist/pathmnist/resnet18_from224_to224",
        preprocess_num_workers=0,
    ),
    "tissuemnist_64": TargetSpec(
        target_id="tissuemnist_64",
        dataset_name="tissuemnist",
        raw_size=64,
        resize_to=224,
        data_dir="data/processed/medmnist/tissuemnist/resnet18_from64_to224",
        preprocess_num_workers=4,
    ),
    "tissuemnist_224": TargetSpec(
        target_id="tissuemnist_224",
        dataset_name="tissuemnist",
        raw_size=224,
        resize_to=224,
        data_dir="data/processed/medmnist/tissuemnist/resnet18_from224_to224",
        preprocess_num_workers=0,
    ),
}

TARGET_ORDER = list(TARGET_SPECS.keys())


def parse_targets(target_text: Optional[str]) -> List[str]:
    if not target_text:
        return TARGET_ORDER.copy()

    targets = []
    for token in str(target_text).split(","):
        target_id = token.strip().lower()
        if not target_id:
            continue
        if target_id not in TARGET_SPECS:
            raise ValueError(
                f"Unsupported target '{target_id}'. Expected one of {sorted(TARGET_SPECS)}."
            )
        targets.append(target_id)

    if not targets:
        raise ValueError("At least one target is required.")
    return targets


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Dict[str, Any]):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def project_relative(path: Path) -> str:
    try:
        return str(path.resolve(strict=False).relative_to(PROJECT_ROOT.resolve(strict=False)))
    except ValueError:
        return str(path)


def project_path(path_text: str) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve(strict=False)


def normalize_project_path(path_text: str) -> str:
    return project_relative(project_path(path_text)).replace("\\", "/")


def summarize_metric(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan")}
    values = [float(value) for value in values]
    return {
        "mean": float(mean(values)),
        "std": float(pstdev(values)) if len(values) > 1 else 0.0,
    }


def list_run_dirs(results_dir: Path) -> set[str]:
    if not results_dir.exists():
        return set()
    return {path.name for path in results_dir.iterdir() if path.is_dir()}


def find_new_run_dir(results_dir: Path, before: set[str]) -> Path:
    after = [path for path in results_dir.iterdir() if path.is_dir() and path.name not in before]
    if len(after) != 1:
        raise RuntimeError(
            f"Expected exactly one new run directory in {results_dir}, got {[path.name for path in after]}"
        )
    return after[0]


def command_to_text(command: Sequence[str]) -> str:
    return subprocess.list2cmdline(list(command))


def run_command(command: Sequence[str]):
    print(f"[INFO] Running command: {command_to_text(command)}")
    subprocess.run(list(command), cwd=PROJECT_ROOT, check=True)


def build_preprocess_command(spec: TargetSpec) -> List[str]:
    return [
        sys.executable,
        "src/preprocessing/medmnist_preprocess.py",
        "--dataset",
        spec.dataset_name,
        "--size",
        str(spec.raw_size),
        "--resize_to",
        str(spec.resize_to),
        "--batch_size",
        str(spec.batch_size),
        "--num_workers",
        str(spec.preprocess_num_workers),
        "--output_dir",
        spec.data_dir,
    ]


def build_train_command(spec: TargetSpec) -> List[str]:
    return [
        sys.executable,
        "scripts/run_medmnist_baselines.py",
        "--dataset",
        spec.dataset_name,
        "--data_dir",
        spec.data_dir,
        "--seeds",
        ",".join(str(seed) for seed in SUITE_CONFIG["seeds"]),
        "--subset_seed",
        str(SUITE_CONFIG["subset_seed"]),
        "--class_weight",
        str(SUITE_CONFIG["class_weight"]),
        "--max_train_samples",
        str(SUITE_CONFIG["max_train_samples"]),
        "--max_val_samples",
        str(SUITE_CONFIG["max_val_samples"]),
        "--max_test_samples",
        str(SUITE_CONFIG["max_test_samples"]),
        "--C_linear",
        str(SUITE_CONFIG["C_linear"]),
        "--C_rbf",
        str(SUITE_CONFIG["C_rbf"]),
        "--gamma_rbf",
        str(SUITE_CONFIG["gamma_rbf"]),
        "--C_qsvm",
        str(SUITE_CONFIG["C_qsvm"]),
        "--reps",
        str(SUITE_CONFIG["reps"]),
        "--k_reupload",
        str(SUITE_CONFIG["k_reupload"]),
    ]


def preprocess_info_matches(dataset_info: Dict[str, Any], spec: TargetSpec) -> bool:
    dataset_name = str(dataset_info.get("dataset_name", "")).lower()
    raw_size = int(dataset_info.get("raw_size", dataset_info.get("size", -1)))
    resize_to = int(dataset_info.get("resize_to", dataset_info.get("size", -1)))
    return (
        dataset_name == spec.dataset_name
        and raw_size == spec.raw_size
        and resize_to == spec.resize_to
    )


def get_preprocess_state(spec: TargetSpec) -> Tuple[bool, Optional[Path], Optional[Dict[str, Any]], Optional[str]]:
    dataset_info_path = project_path(spec.data_dir) / "dataset_info.json"
    if not dataset_info_path.exists():
        return False, dataset_info_path, None, "dataset_info.json not found"

    dataset_info = load_json(dataset_info_path)
    if not preprocess_info_matches(dataset_info, spec):
        return False, dataset_info_path, dataset_info, "dataset_info.json does not match target spec"
    return True, dataset_info_path, dataset_info, None


def parse_seeds(raw_value: Any) -> List[int]:
    if isinstance(raw_value, list):
        return [int(value) for value in raw_value]
    if raw_value is None:
        return []
    if isinstance(raw_value, (int, float)):
        return [int(raw_value)]
    tokens = []
    for token in str(raw_value).split(","):
        token = token.strip()
        if token:
            tokens.append(int(token))
    return tokens


def summary_matches(summary_payload: Dict[str, Any], spec: TargetSpec) -> bool:
    config = summary_payload.get("config", {})
    dataset_info = summary_payload.get("dataset_info", {})

    dataset_name = str(dataset_info.get("dataset_name", "")).lower()
    raw_size = int(dataset_info.get("raw_size", dataset_info.get("size", -1)))
    resize_to = int(dataset_info.get("resize_to", dataset_info.get("size", -1)))
    data_dir = config.get("data_dir")

    if dataset_name != spec.dataset_name:
        return False
    if raw_size != spec.raw_size or resize_to != spec.resize_to:
        return False
    if not data_dir or normalize_project_path(data_dir) != normalize_project_path(spec.data_dir):
        return False
    if parse_seeds(config.get("seeds")) != SUITE_CONFIG["seeds"]:
        return False
    if int(config.get("subset_seed", -1)) != SUITE_CONFIG["subset_seed"]:
        return False
    if int(config.get("max_train_samples", -1)) != SUITE_CONFIG["max_train_samples"]:
        return False
    if int(config.get("max_val_samples", -1)) != SUITE_CONFIG["max_val_samples"]:
        return False
    if int(config.get("max_test_samples", -1)) != SUITE_CONFIG["max_test_samples"]:
        return False
    if str(config.get("class_weight", "")) != SUITE_CONFIG["class_weight"]:
        return False
    if float(config.get("C_linear", float("nan"))) != SUITE_CONFIG["C_linear"]:
        return False
    if float(config.get("C_rbf", float("nan"))) != SUITE_CONFIG["C_rbf"]:
        return False
    if str(config.get("gamma_rbf", "")) != SUITE_CONFIG["gamma_rbf"]:
        return False
    if float(config.get("C_qsvm", float("nan"))) != SUITE_CONFIG["C_qsvm"]:
        return False
    if int(config.get("reps", -1)) != SUITE_CONFIG["reps"]:
        return False
    if int(config.get("k_reupload", -1)) != SUITE_CONFIG["k_reupload"]:
        return False
    return True


def find_matching_summaries(spec: TargetSpec) -> List[Path]:
    matches: List[Path] = []
    if not SUMMARY_ROOT.exists():
        return matches

    for summary_path in SUMMARY_ROOT.glob("*/aggregate_summary.json"):
        try:
            summary_payload = load_json(summary_path)
        except (json.JSONDecodeError, OSError):
            continue
        if summary_matches(summary_payload, spec):
            matches.append(summary_path)

    matches.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return matches


def load_run_summary_from_record(record: Dict[str, Any]) -> Dict[str, Any]:
    summary_path_text = record.get("summary_path")
    if summary_path_text:
        summary_path = project_path(summary_path_text)
    else:
        summary_path = project_path(record["run_dir"]) / "summary.json"
    return load_json(summary_path)


def compute_accuracy_from_predictions(predictions_path: Path) -> float:
    npz_obj = np.load(predictions_path, allow_pickle=True)
    y_true = np.asarray(npz_obj["y_true"], dtype=np.int64).reshape(-1)
    y_pred = np.asarray(npz_obj["y_pred"], dtype=np.int64).reshape(-1)
    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Prediction file has inconsistent lengths: len(y_true)={len(y_true)}, len(y_pred)={len(y_pred)}"
        )
    return float(np.mean(y_true == y_pred))


def get_test_accuracy_from_run_record(record: Dict[str, Any]) -> Tuple[float, str]:
    run_summary = load_run_summary_from_record(record)
    run_accuracy = run_summary.get("test_metrics", {}).get("accuracy")
    if run_accuracy is not None and math.isfinite(float(run_accuracy)):
        return float(run_accuracy), "run_summary"

    predictions_path_text = run_summary.get("artifacts", {}).get("test_predictions")
    if predictions_path_text:
        predictions_path = project_path(predictions_path_text)
    else:
        predictions_path = project_path(record["run_dir"]) / "test_predictions.npz"

    return compute_accuracy_from_predictions(predictions_path), "test_predictions.npz"


def resolve_model_accuracy(
    summary_payload: Dict[str, Any],
    model_name: str,
) -> Tuple[float, float, Dict[str, Any]]:
    aggregate_item = summary_payload.get("aggregate_test_metrics", {}).get(model_name)
    accuracy_summary = None
    if isinstance(aggregate_item, dict):
        accuracy_summary = aggregate_item.get("test_accuracy")

    if isinstance(accuracy_summary, dict) and "mean" in accuracy_summary:
        mean_value = float(accuracy_summary["mean"])
        std_value = float(accuracy_summary.get("std", 0.0))
        if math.isfinite(mean_value):
            return mean_value, std_value, {"source": "aggregate_summary"}

    per_seed_records = [
        record for record in summary_payload.get("per_seed_runs", []) if record.get("model_name") == model_name
    ]
    if not per_seed_records:
        raise KeyError(f"No per-seed records found for model={model_name}")

    per_seed_values = []
    source_details = []
    for record in per_seed_records:
        accuracy_value, source_name = get_test_accuracy_from_run_record(record)
        per_seed_values.append(float(accuracy_value))
        source_details.append(
            {
                "seed": int(record["seed"]),
                "run_dir": record["run_dir"],
                "accuracy": float(accuracy_value),
                "source": source_name,
            }
        )

    metric_summary = summarize_metric(per_seed_values)
    return metric_summary["mean"], metric_summary["std"], {
        "source": "recomputed_from_predictions",
        "per_seed": source_details,
    }


def collect_target_result(spec: TargetSpec, summary_path: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    summary_payload = load_json(summary_path)
    row = {
        "target_id": spec.target_id,
        "dataset_name": spec.dataset_name,
        "raw_size": spec.raw_size,
        "resize_to": spec.resize_to,
    }
    model_sources = {}
    for model_name in MODEL_NAMES:
        accuracy_mean, accuracy_std, source_info = resolve_model_accuracy(summary_payload, model_name)
        row[model_name] = accuracy_mean
        model_sources[model_name] = {
            "accuracy_mean": accuracy_mean,
            "accuracy_std": accuracy_std,
            **source_info,
        }
    return row, model_sources


def write_comparison_csv(path: Path, rows: Sequence[Dict[str, Any]]):
    fieldnames = ["target_id", "dataset_name", "raw_size", "resize_to", *MODEL_NAMES]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def format_float(value: float) -> str:
    return f"{float(value):.4f}"


def write_comparison_markdown(path: Path, rows: Sequence[Dict[str, Any]], selected_targets: Sequence[str]):
    lines = [
        "# MedMNIST Test Accuracy Comparison",
        "",
        "- Scope: 9-target MedMNIST suite with single-seed smoke-test settings.",
        f"- Targets: {', '.join(selected_targets)}",
        (
            f"- Config: seed={SUITE_CONFIG['seed']}, subset_seed={SUITE_CONFIG['subset_seed']}, "
            f"train/val/test={SUITE_CONFIG['max_train_samples']}/{SUITE_CONFIG['max_val_samples']}/{SUITE_CONFIG['max_test_samples']}, "
            f"class_weight={SUITE_CONFIG['class_weight']}, reps={SUITE_CONFIG['reps']}, k_reupload={SUITE_CONFIG['k_reupload']}"
        ),
        "",
        "| dataset_size | linear_svm | rbf_svm | std_qsvm | reqsvm |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['target_id']} | {format_float(row['linear_svm'])} | {format_float(row['rbf_svm'])} | "
            f"{format_float(row['std_qsvm'])} | {format_float(row['reqsvm'])} |"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def print_action_header(title: str):
    print("=" * 80)
    print(f"[INFO] {title}")
    print("=" * 80)


def run_training(train_command: Sequence[str]) -> Path:
    before = list_run_dirs(SUMMARY_ROOT)
    run_command(train_command)
    run_dir = find_new_run_dir(SUMMARY_ROOT, before)
    summary_path = run_dir / "aggregate_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"aggregate_summary.json not found in {run_dir}")
    return summary_path


def build_manifest_payload(
    output_dir: Path,
    selected_targets: Sequence[str],
    dry_run: bool,
    force_preprocess: bool,
    force_train: bool,
) -> Dict[str, Any]:
    targets = []
    for target_id in selected_targets:
        spec = TARGET_SPECS[target_id]
        targets.append(
            {
                **asdict(spec),
                "preprocess_command": build_preprocess_command(spec),
                "train_command": build_train_command(spec),
            }
        )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": project_relative(output_dir),
        "suite_command": command_to_text([sys.executable, *sys.argv]),
        "dry_run": bool(dry_run),
        "force_preprocess": bool(force_preprocess),
        "force_train": bool(force_train),
        "config": SUITE_CONFIG,
        "targets": targets,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Run the MedMNIST nine-target suite with preprocess reuse, training reuse, and test-accuracy comparison outputs."
    )
    parser.add_argument(
        "--targets",
        type=str,
        default=",".join(TARGET_ORDER),
        help="Comma-separated target ids. Default is the full nine-target suite.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Only print planned actions.")
    parser.add_argument("--force_preprocess", action="store_true", help="Re-run preprocessing for selected targets.")
    parser.add_argument("--force_train", action="store_true", help="Re-run training for selected targets.")
    args = parser.parse_args()

    selected_targets = parse_targets(args.targets)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = SUMMARY_ROOT / f"medmnist_suite_{timestamp}"

    print_action_header("MedMNIST Suite")
    print(f"[INFO] Dry run          : {args.dry_run}")
    print(f"[INFO] Force preprocess : {args.force_preprocess}")
    print(f"[INFO] Force train      : {args.force_train}")
    print(f"[INFO] Selected targets : {selected_targets}")
    print(f"[INFO] Output dir       : {output_dir}")

    manifest_payload = build_manifest_payload(
        output_dir=output_dir,
        selected_targets=selected_targets,
        dry_run=args.dry_run,
        force_preprocess=args.force_preprocess,
        force_train=args.force_train,
    )

    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=False)
        save_json(output_dir / "suite_manifest.json", manifest_payload)

    source_records = []
    comparison_rows = []

    for target_id in selected_targets:
        spec = TARGET_SPECS[target_id]
        preprocess_command = build_preprocess_command(spec)
        train_command = build_train_command(spec)

        print_action_header(f"Target {spec.target_id}")

        preprocess_ok, dataset_info_path, dataset_info, preprocess_reason = get_preprocess_state(spec)
        should_run_preprocess = args.force_preprocess or not preprocess_ok
        preprocess_status = "reuse"
        if args.force_preprocess:
            preprocess_status = "forced_rerun" if not args.dry_run else "planned_forced_rerun"
        elif should_run_preprocess:
            preprocess_status = "run" if not args.dry_run else "planned_run"

        if should_run_preprocess:
            print(f"[INFO] Preprocess action: {preprocess_status}")
            print(f"[INFO] Preprocess reason: {preprocess_reason or 'force_preprocess=True'}")
            if not args.dry_run:
                run_command(preprocess_command)
                preprocess_ok, dataset_info_path, dataset_info, preprocess_reason = get_preprocess_state(spec)
                if not preprocess_ok:
                    raise RuntimeError(
                        f"Preprocess validation failed after command for {spec.target_id}: {preprocess_reason}"
                    )
        else:
            print(f"[INFO] Preprocess action: reuse ({project_relative(dataset_info_path)})")

        matched_summaries = find_matching_summaries(spec)
        matched_summary_paths = [project_relative(path) for path in matched_summaries]

        summary_path: Optional[Path] = None
        training_status = "reuse"
        should_run_train = args.force_train or should_run_preprocess or not matched_summaries
        if args.force_train:
            training_status = "forced_rerun" if not args.dry_run else "planned_forced_rerun"
        elif should_run_preprocess:
            training_status = "run_after_preprocess" if not args.dry_run else "planned_run_after_preprocess"
        elif not matched_summaries:
            training_status = "run" if not args.dry_run else "planned_run"

        if not should_run_train and matched_summaries:
            summary_path = matched_summaries[0]
            print(f"[INFO] Training action : reuse ({project_relative(summary_path)})")
        else:
            print(f"[INFO] Training action : {training_status}")
            if matched_summary_paths:
                print(f"[INFO] Matched summaries ignored: {matched_summary_paths}")
            if not args.dry_run:
                summary_path = run_training(train_command)
                print(f"[INFO] New summary path: {project_relative(summary_path)}")

        model_sources = None
        if summary_path is not None:
            comparison_row, model_sources = collect_target_result(spec, summary_path)
            comparison_rows.append(comparison_row)

        source_records.append(
            {
                "target": asdict(spec),
                "preprocess": {
                    "status": preprocess_status,
                    "reason": preprocess_reason,
                    "dataset_info_path": project_relative(dataset_info_path) if dataset_info_path else None,
                    "command": preprocess_command,
                },
                "training": {
                    "status": training_status,
                    "matched_summaries": matched_summary_paths,
                    "selected_summary": project_relative(summary_path) if summary_path else None,
                    "command": train_command,
                },
                "model_accuracy_sources": model_sources,
            }
        )

    if args.dry_run:
        print_action_header("Dry Run Summary")
        print(json.dumps({"output_dir": project_relative(output_dir), "targets": source_records}, ensure_ascii=False, indent=2))
        return

    rows_by_target = {row["target_id"]: row for row in comparison_rows}
    ordered_rows = [rows_by_target[target_id] for target_id in selected_targets if target_id in rows_by_target]

    if len(ordered_rows) != len(selected_targets):
        missing = [target_id for target_id in selected_targets if target_id not in rows_by_target]
        raise RuntimeError(f"Missing comparison rows for targets: {missing}")

    summary_sources_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": project_relative(output_dir),
        "config": SUITE_CONFIG,
        "targets": source_records,
    }
    save_json(output_dir / "summary_sources.json", summary_sources_payload)
    write_comparison_csv(output_dir / "test_accuracy_comparison.csv", ordered_rows)
    write_comparison_markdown(output_dir / "test_accuracy_comparison.md", ordered_rows, selected_targets)

    print_action_header("Suite Outputs")
    print(f"[INFO] Manifest        : {output_dir / 'suite_manifest.json'}")
    print(f"[INFO] Summary sources : {output_dir / 'summary_sources.json'}")
    print(f"[INFO] CSV table       : {output_dir / 'test_accuracy_comparison.csv'}")
    print(f"[INFO] Markdown table  : {output_dir / 'test_accuracy_comparison.md'}")


if __name__ == "__main__":
    main()
