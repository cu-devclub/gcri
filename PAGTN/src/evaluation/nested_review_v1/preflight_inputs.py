#!/usr/bin/env python
"""Read-only provenance and partition preflight for nested tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from protocol import INTERNAL_TASK_ORDER, load_candidates, sha256


EXPECTED_LABELS = {
    "SP-KV": 406,
    "NP-KV": 11049,
    "P-KV": 3569,
    "SP-VAN": 32068,
    "NP-VAN": 6294,
    "P-VAN": 3434,
    "MP-KV": 78,
    "MP-VAN": 54,
}


def verify_partitions(fold: dict, total: int) -> dict[str, int]:
    parts = {
        "inner_train": list(map(int, fold["inner_train_row_ids"])),
        "inner_val": list(map(int, fold["inner_val_row_ids"])),
        "outer_test": list(map(int, fold["outer_test_row_ids"])),
    }
    sets = {name: set(values) for name, values in parts.items()}
    if any(len(values) != len(sets[name]) for name, values in parts.items()):
        raise RuntimeError("Duplicate IDs within a nested partition")
    if sets["inner_train"] & sets["inner_val"]:
        raise RuntimeError("Inner training and validation overlap")
    if sets["inner_train"] & sets["outer_test"] or sets["inner_val"] & sets["outer_test"]:
        raise RuntimeError("Outer test overlaps model-development IDs")
    if set.union(*sets.values()) != set(range(total)):
        raise RuntimeError("Nested partitions do not cover the dataset exactly once")
    return {name: len(values) for name, values in parts.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-root", type=Path, required=True)
    parser.add_argument("--deepgcn-root", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pagtn = args.pagtn_root.resolve()
    deep = args.deepgcn_root.resolve()
    candidate_payload = load_candidates(args.candidates.resolve())

    mtl_csv = pagtn / "data" / "multi_task_8RI_NIST_midpolar_full.csv"
    mtl_split = pagtn / "data" / "splits" / "outer_test_cv_v1" / "mtl8_outer_test_k5_seed72.json"
    split = json.loads(mtl_split.read_text())
    if split["dataset_sha256"] != sha256(mtl_csv):
        raise RuntimeError("MTL dataset/split hash mismatch")
    if tuple(split["task_order"]) != INTERNAL_TASK_ORDER:
        raise RuntimeError("MTL split task order changed")
    mtl_folds = [verify_partitions(fold, split["total_rows"]) for fold in split["folds"]]
    for fold in split["folds"]:
        for partition in ("inner_train", "inner_val", "outer_test"):
            counts = fold[f"{partition}_label_counts"]
            if set(counts) != set(INTERNAL_TASK_ORDER) or min(counts.values()) <= 0:
                raise RuntimeError(f"Invalid MTL label counts in {partition}")

    stl_audit = {}
    for task in INTERNAL_TASK_ORDER:
        csv_path = pagtn / "data" / "single-tasks-8task-full" / f"{task}_single_task.csv"
        split_path = (
            pagtn / "data" / "splits" / "outer_test_cv_v1" / "single_tasks"
            / f"{task}_outer_test_k5_seed72.json"
        )
        endpoint_split = json.loads(split_path.read_text())
        if endpoint_split["single_task_csv_sha256"] != sha256(csv_path):
            raise RuntimeError(f"{task}: dataset/split hash mismatch")
        if endpoint_split["total_rows"] != EXPECTED_LABELS[task]:
            raise RuntimeError(f"{task}: unexpected endpoint row count")
        stl_audit[task] = {
            "csv_sha256": sha256(csv_path),
            "split_sha256": sha256(split_path),
            "folds": [
                verify_partitions(fold, endpoint_split["total_rows"])
                for fold in endpoint_split["folds"]
            ],
        }

    pagtn_mtl_features = pagtn / "data" / "featurized" / "multi_task_8RI_NIST_midpolar_full"
    if not pagtn_mtl_features.is_dir() or not (pagtn_mtl_features / "0.pt").is_file():
        raise FileNotFoundError(pagtn_mtl_features)
    for task in INTERNAL_TASK_ORDER:
        graph_dir = pagtn / "data" / "featurized" / "single-tasks" / f"{task}_single_task"
        if not graph_dir.is_dir() or not (graph_dir / "0.pt").is_file():
            raise FileNotFoundError(graph_dir)

    deep_mtl_manifest_path = deep / "data" / "processed" / "gcri_mtl_graphs" / "manifest.json"
    deep_mtl_manifest = json.loads(deep_mtl_manifest_path.read_text())
    if deep_mtl_manifest["csv_sha256"] != sha256(mtl_csv):
        raise RuntimeError("DeepGCN MTL graph cache is stale")
    for task in INTERNAL_TASK_ORDER:
        manifest_path = deep / "data" / "processed" / "gcri_graphs" / task / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if manifest["csv_sha256"] != stl_audit[task]["csv_sha256"]:
            raise RuntimeError(f"DeepGCN {task} graph cache is stale")

    result = {
        "status": "PASS",
        "candidate_file": str(args.candidates.resolve()),
        "candidate_file_sha256": sha256(args.candidates),
        "candidate_schema": candidate_payload["schema"],
        "mtl_dataset_sha256": sha256(mtl_csv),
        "mtl_outer_split_sha256": sha256(mtl_split),
        "mtl_folds": mtl_folds,
        "stl": stl_audit,
        "deepgcn_mtl_manifest_sha256": sha256(deep_mtl_manifest_path),
    }
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.output.resolve().write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

