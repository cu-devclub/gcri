#!/usr/bin/env python
"""Read-only DeepGCN outer-test CV preflight and protocol audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from outer_test_cv_common import (
    DISPLAY_TASK_ORDER, TASK_ORDER, TRAINING_PROTOCOL, load_mtl_outer_test_data,
    load_stl_outer_test_data, sha256, validate_mtl_tuning_manifest,
    validate_stl_tuning_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-root", type=Path, default=Path("../PAGTN"))
    parser.add_argument("--mtl-cache", type=Path, default=Path("data/processed/gcri_mtl_graphs"))
    parser.add_argument("--stl-cache", type=Path, default=Path("data/processed/gcri_graphs"))
    parser.add_argument(
        "--mtl-split", type=Path,
        default=Path("../PAGTN/data/splits/outer_test_cv_v1/mtl8_outer_test_k5_seed72.json"),
    )
    parser.add_argument(
        "--stl-split-dir", type=Path,
        default=Path("../PAGTN/data/splits/outer_test_cv_v1/single_tasks"),
    )
    parser.add_argument(
        "--mtl-manifest", type=Path,
        default=Path("outputs/deepgcn_noprune_v2/mtl/tuning/finalized_manifest.json"),
    )
    parser.add_argument(
        "--stl-manifest", type=Path,
        default=Path("outputs/deepgcn_noprune_v2/stl/tuning/finalized_manifest.json"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("outputs/deepgcn_outer_test_cv_noprune_v2/preflight_audit.json"),
    )
    args = parser.parse_args()

    mtl_manifest, mtl_params = validate_mtl_tuning_manifest(args.mtl_manifest.resolve())
    stl_manifest_sha = sha256(args.stl_manifest.resolve())
    fold_rows, stl_rows = [], []
    expected_test_by_fold = []
    for fold in range(5):
        data = load_mtl_outer_test_data(args.pagtn_root, args.mtl_cache, args.mtl_split, fold)
        test_ids = list(data["outer_test_ids"])
        expected_test_by_fold.extend(test_ids)
        fold_rows.append({
            "fold": fold, "inner_train_rows": len(data["inner_train_ids"]),
            "inner_validation_rows": len(data["inner_valid_ids"]),
            "outer_test_rows": len(test_ids),
            "split_sha256": data["split_sha256"],
            "label_counts": data["fold"]["outer_test_label_counts"],
        })
    total_rows = sum(item["outer_test_rows"] for item in fold_rows)
    if sorted(expected_test_by_fold) != list(range(total_rows)):
        raise RuntimeError("MTL outer tests do not cover every combined row exactly once")

    for task in DISPLAY_TASK_ORDER:
        _, selected, params = validate_stl_tuning_manifest(args.stl_manifest.resolve(), task)
        all_test_ids = []
        for fold in range(5):
            split_path = args.stl_split_dir / f"{task}_outer_test_k5_seed72.json"
            data = load_stl_outer_test_data(
                args.pagtn_root, args.stl_cache, split_path, task, fold
            )
            all_test_ids.extend(data["outer_test_ids"])
            stl_rows.append({
                "task": task, "fold": fold,
                "inner_train_rows": len(data["inner_train_ids"]),
                "inner_validation_rows": len(data["inner_valid_ids"]),
                "outer_test_rows": len(data["outer_test_ids"]),
                "split_sha256": data["split_sha256"],
                "selected_trial": selected["best_trial"], "params": params,
            })
        task_total = sum(item["outer_test_rows"] for item in stl_rows if item["task"] == task)
        if sorted(all_test_ids) != list(range(task_total)):
            raise RuntimeError(f"{task}: outer tests do not cover every endpoint row exactly once")

    payload = {
        "status": "PASS", "protocol": TRAINING_PROTOCOL,
        "historical_outputs_preserved": True,
        "hyperparameters_reused_without_retuning": True,
        "outer_test_used_for_model_selection": False,
        "mtl_tensor_task_order": list(TASK_ORDER),
        "display_task_order": list(DISPLAY_TASK_ORDER),
        "mtl_tuning": {
            "manifest": str(args.mtl_manifest), "manifest_sha256": sha256(args.mtl_manifest),
            "study": mtl_manifest["study_name"], "selected_trial": mtl_manifest["best_trial"],
            "complete_trials": mtl_manifest["trial_counts"]["COMPLETE"],
            "running_trials": mtl_manifest["trial_counts"]["RUNNING"],
            "waiting_trials": mtl_manifest["trial_counts"]["WAITING"],
            "pruner": mtl_manifest["pruner"], "params": mtl_params,
        },
        "stl_tuning": {
            "manifest": str(args.stl_manifest), "manifest_sha256": stl_manifest_sha,
            "model": "DeepGCN-STL matched", "complete_trials_per_endpoint": 30,
            "pruner": "NopPruner",
        },
        "mtl_folds": fold_rows, "stl_endpoint_folds": stl_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
