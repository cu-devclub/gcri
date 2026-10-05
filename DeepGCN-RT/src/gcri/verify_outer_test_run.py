#!/usr/bin/env python
"""Verify a DeepGCN smoke/canary/fold before releasing downstream jobs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from outer_test_cv_common import SPLIT_SCHEMA, TASK_ORDER, TRAINING_PROTOCOL, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("mtl", "stl"), required=True)
    parser.add_argument("--task")
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument("--fold-dir", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--minimum-history-rows", type=int, default=1)
    parser.add_argument("--audit-output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "stl" and not args.task:
        raise ValueError("--task is required for STL verification")

    names = ["config.json", "inner_validation_metrics.json", "outer_test_metrics.json",
             "history.csv", "best_model_weight.pth", "last_state.pth"]
    prediction_name = (
        "outer_test_predictions_labeled.csv" if args.mode == "mtl"
        else "outer_test_predictions.csv"
    )
    names.append(prediction_name)
    missing = [name for name in names if not (args.fold_dir / name).is_file()
               or (args.fold_dir / name).stat().st_size == 0]
    if missing:
        raise RuntimeError(f"Missing/empty required artifacts: {missing}")

    config = json.loads((args.fold_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((args.fold_dir / "outer_test_metrics.json").read_text(encoding="utf-8"))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    history = pd.read_csv(args.fold_dir / "history.csv")
    predictions = pd.read_csv(args.fold_dir / prediction_name)
    if config.get("protocol") != TRAINING_PROTOCOL or metrics.get("protocol") != TRAINING_PROTOCOL:
        raise RuntimeError("Training protocol mismatch")
    if config.get("split_schema") != SPLIT_SCHEMA or metrics.get("split_schema") != SPLIT_SCHEMA:
        raise RuntimeError("Split schema mismatch")
    if config.get("split_sha256") != sha256(args.split) or metrics.get("split_sha256") != sha256(args.split):
        raise RuntimeError("Recorded split SHA-256 mismatch")
    if config.get("outer_test_used_for_model_selection") is not False:
        raise RuntimeError("Config does not affirm outer-test isolation")
    if metrics.get("outer_test_used_for_model_selection") is not False:
        raise RuntimeError("Metrics do not affirm outer-test isolation")
    if config.get("wandb_mode") != "online" or not config.get("wandb_run_url"):
        raise RuntimeError("W&B online initialization was not recorded")
    if len(history) < args.minimum_history_rows:
        raise RuntimeError("Too few completed epochs")
    if "max_gpu_memory_allocated_bytes" not in history or history["max_gpu_memory_allocated_bytes"].max() <= 0:
        raise RuntimeError("Positive GPU memory use was not recorded")
    if not predictions["row_id"].notna().all():
        raise RuntimeError("Prediction row IDs contain missing values")

    fold = split["folds"][args.fold]
    if args.mode == "mtl":
        expected_rows = set(map(int, fold["outer_test_row_ids"]))
        if set(predictions["row_id"].astype(int)) != expected_rows:
            raise RuntimeError("MTL labeled predictions do not cover every outer-test molecule with a label")
        observed = predictions.groupby("task").size().to_dict()
        expected_counts = fold["outer_test_label_counts"]
        if observed != expected_counts:
            raise RuntimeError(f"MTL endpoint counts differ: observed={observed}, expected={expected_counts}")
        if set(predictions["task"]) != set(TASK_ORDER):
            raise RuntimeError("MTL prediction task coverage is incomplete")
        outer_value = metrics["outer_test"]["macro_mae"]
    else:
        if config.get("task") != args.task or metrics.get("task") != args.task:
            raise RuntimeError("STL task identity mismatch")
        expected_rows = list(map(int, fold["outer_test_row_ids"]))
        if sorted(predictions["row_id"].astype(int)) != sorted(expected_rows):
            raise RuntimeError("STL predictions do not exactly cover outer-test rows")
        outer_value = metrics["outer_test"]["mae"]

    audit = {
        "status": "PASS", "mode": args.mode, "task": args.task,
        "fold": args.fold, "history_rows": int(len(history)),
        "prediction_rows": int(len(predictions)), "outer_test_metric": float(outer_value),
        "wandb_run_url": config["wandb_run_url"],
        "split_sha256": config["split_sha256"],
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
