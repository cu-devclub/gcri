#!/usr/bin/env python
"""Verify one disposable or production corrected LOTO run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from protocol import (
    DATASET_SHA256, EXPECTED_SELECTED_PARAMS, FROZEN_MANIFEST_SHA256,
    PROTOCOL, SPLIT_SHA256, TASK_ORDER,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--log-root", type=Path, required=True)
    parser.add_argument("--omitted-task", choices=TASK_ORDER, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--split", type=Path, default=Path("data/splits/outer_test_cv_v1/mtl8_outer_test_k5_seed72.json"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    output = args.output.resolve()
    checkpoint_dir = args.checkpoint_dir.resolve()
    marker = json.loads((output / "COMPLETE.json").read_text(encoding="utf-8"))
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((output / "outer_test_metrics.json").read_text(encoding="utf-8"))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    fold_payload = split["folds"][args.fold]

    checks = {
        "complete_marker": marker.get("status") == "COMPLETE",
        "protocol": marker.get("protocol") == PROTOCOL == config.get("protocol"),
        "identity": marker.get("omitted_task") == args.omitted_task and marker.get("fold") == args.fold,
        "dataset_hash": marker.get("dataset_sha256") == DATASET_SHA256,
        "split_hash": marker.get("split_sha256") == SPLIT_SHA256,
        "manifest_hash": marker.get("frozen_config_manifest_sha256") == FROZEN_MANIFEST_SHA256,
        "outer_test_untouched": (
            marker.get("outer_test_used_for_model_selection") is False
            and config.get("outer_test_used_for_model_selection") is False
            and metrics.get("outer_test_used_for_model_selection") is False
        ),
        "selected_params": config.get("selected_hyperparameters") == EXPECTED_SELECTED_PARAMS,
        "zeroed_only_omitted_weight": (
            config.get("active_task_weights", []).count(0.0) == 1
            and config["active_task_weights"][TASK_ORDER.index(args.omitted_task)] == 0.0
        ),
        "wandb_online_recorded": bool(config.get("wandb_run_id") and config.get("wandb_run_url")),
        "gpu_used": int(marker.get("max_gpu_memory_allocated_bytes", 0)) > 0,
        "best_checkpoint_exists": Path(marker.get("best_checkpoint", "")).is_file(),
        "last_checkpoint_exists": (checkpoint_dir / "last.ckpt").is_file(),
        "smoke_flag_matches": bool(config.get("smoke_test")) == args.smoke,
    }

    labeled = pd.read_csv(output / "outer_test_predictions_labeled.csv")
    all_tasks = pd.read_csv(output / "outer_test_predictions_all_tasks.csv")
    expected_label_counts = fold_payload["outer_test_label_counts"]
    actual_label_counts = labeled["task"].value_counts().to_dict()
    checks.update({
        "labeled_partition_is_outer_test": set(labeled["partition"]) == {"outer_test"},
        "all_task_partition_is_outer_test": set(all_tasks["partition"]) == {"outer_test"},
        "labeled_fold_matches": (labeled["fold"].astype(int) == args.fold).all(),
        "labeled_counts_match_split": actual_label_counts == expected_label_counts,
        "all_tasks_cover_every_outer_molecule": len(all_tasks) == 8 * len(fold_payload["outer_test_row_ids"]),
        "labeled_identities_unique": not labeled.duplicated(["task", "row_id"]).any(),
        "all_task_identities_unique": not all_tasks.duplicated(["task", "row_id"]).any(),
        "omitted_target_excluded_from_metrics": (
            metrics.get("outer_test", {}).get("omitted_task_not_evaluated") == args.omitted_task
            and args.omitted_task not in metrics.get("outer_test", {}).get("tasks", {})
        ),
    })

    metric_files = list(args.log_root.resolve().rglob("metrics.csv"))
    epoch_values = []
    for path in metric_files:
        frame = pd.read_csv(path)
        if "epoch" in frame:
            epoch_values.extend(frame["epoch"].dropna().astype(int).tolist())
    checks["at_least_one_epoch_logged"] = bool(epoch_values) and max(epoch_values) >= 0

    payload = {
        "status": "PASS" if all(bool(value) for value in checks.values()) else "FAIL",
        "output": str(output),
        "checks": {key: bool(value) for key, value in checks.items()},
    }
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise RuntimeError("LOTO run verification failed")


if __name__ == "__main__":
    main()
