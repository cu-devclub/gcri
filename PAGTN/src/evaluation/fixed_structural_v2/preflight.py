#!/usr/bin/env python
"""Read-only production preflight for the fixed structural comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from protocol import (
    CANDIDATE_SOURCE_SHA256, DATASET_SHA256, FINAL_SEEDS,
    INTERNAL_TASK_ORDER, MORGAN_SPLIT_SHA256, PRIMARY_SPLIT_SHA256,
    PROTOCOL_TAG, SPLIT_SCHEMES, load_fixed_config, sha256,
)


def verify_combined_split(path: Path, expected_hash: str) -> dict:
    if sha256(path) != expected_hash:
        raise RuntimeError(f"Combined split hash mismatch: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("dataset_sha256") != DATASET_SHA256:
        raise RuntimeError("Combined split dataset hash mismatch")
    if tuple(payload.get("task_order", ())) != INTERNAL_TASK_ORDER:
        raise RuntimeError("Combined split task order mismatch")
    if payload.get("total_rows") != 45718 or len(payload.get("folds", [])) != 5:
        raise RuntimeError("Combined split size/fold count mismatch")
    for fold in payload["folds"]:
        parts = [set(map(int, fold[name])) for name in (
            "inner_train_row_ids", "inner_val_row_ids", "outer_test_row_ids"
        )]
        if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
            raise RuntimeError("Combined split partitions overlap")
        if set.union(*parts) != set(range(45718)):
            raise RuntimeError("Combined split does not cover all rows")
        for partition in ("inner_train", "inner_val", "outer_test"):
            counts = fold.get(f"{partition}_label_counts", {})
            if set(counts) != set(INTERNAL_TASK_ORDER) or min(map(int, counts.values())) <= 0:
                raise RuntimeError("Combined split endpoint counts are incomplete")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-root", type=Path, required=True)
    parser.add_argument("--deepgcn-root", type=Path, required=True)
    parser.add_argument("--fixed-config", type=Path, required=True)
    parser.add_argument("--candidate-source", type=Path, required=True)
    parser.add_argument("--primary-split", type=Path, required=True)
    parser.add_argument("--cluster-split", type=Path, required=True)
    parser.add_argument("--endpoint-split-root", type=Path, required=True)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pagtn, deep = args.pagtn_root.resolve(), args.deepgcn_root.resolve()
    config = load_fixed_config(args.fixed_config.resolve())
    if sha256(args.candidate_source.resolve()) != CANDIDATE_SOURCE_SHA256:
        raise RuntimeError("Candidate-source hash differs from protocol")
    candidate_payload = json.loads(args.candidate_source.read_text(encoding="utf-8"))
    pagtn_candidate = candidate_payload["pagtn"][4]
    deep_candidate = candidate_payload["deepgcn"][4]
    if pagtn_candidate != {
        "candidate_id": 4, "num_layers": 3, "hidden_features": 256,
        "dropout": 0.2, "learning_rate": 0.0003, "step_size": 70,
        "gamma": 0.5, "task_weight_scheme": "equal",
    } or deep_candidate != {
        "candidate_id": 4, "num_layers": 8, "hidden_dim": 200,
        "dropout": 0.2, "learning_rate": 0.0003, "weight_decay": 0.0,
        "batch_size": 32, "task_weight_scheme": "equal",
    }:
        raise RuntimeError("Candidate 4 differs from the fixed configuration")
    mtl_csv = pagtn / "data" / "multi_task_8RI_NIST_midpolar_full.csv"
    if sha256(mtl_csv) != DATASET_SHA256:
        raise RuntimeError("Combined dataset hash mismatch")
    combined = {
        "primary": verify_combined_split(args.primary_split.resolve(), PRIMARY_SPLIT_SHA256),
        "morgan_cluster": verify_combined_split(args.cluster_split.resolve(), MORGAN_SPLIT_SHA256),
    }

    endpoint_audit = {}
    for scheme in SPLIT_SCHEMES:
        endpoint_audit[scheme] = {}
        for task in INTERNAL_TASK_ORDER:
            csv_path = pagtn / "data" / "single-tasks-8task-full" / f"{task}_single_task.csv"
            split_path = args.endpoint_split_root.resolve() / scheme / "single_tasks" / f"{task}_fixed_{scheme}_k5.json"
            payload = json.loads(split_path.read_text(encoding="utf-8"))
            if payload.get("task") != task or payload.get("scheme") != scheme:
                raise RuntimeError(f"{scheme}/{task}: endpoint split identity mismatch")
            if payload.get("single_task_csv_sha256") != sha256(csv_path):
                raise RuntimeError(f"{scheme}/{task}: endpoint CSV hash mismatch")
            if payload.get("combined_split_sha256") != sha256(
                args.primary_split.resolve() if scheme == "primary" else args.cluster_split.resolve()
            ):
                raise RuntimeError(f"{scheme}/{task}: parent split hash mismatch")
            expected_counts = []
            for fold_index, fold in enumerate(payload["folds"]):
                counts = {
                    name: len(fold[f"{name}_row_ids"])
                    for name in ("inner_train", "inner_val", "outer_test")
                }
                parent = combined[scheme]["folds"][fold_index]
                for partition, value in counts.items():
                    if value != int(parent[f"{partition}_label_counts"][task]):
                        raise RuntimeError(f"{scheme}/{task}/fold{fold_index}: count mismatch")
                expected_counts.append(counts)
            endpoint_audit[scheme][task] = {
                "csv_sha256": sha256(csv_path), "split_sha256": sha256(split_path),
                "counts": expected_counts,
            }

    pagtn_mtl_features = pagtn / "data" / "featurized" / "multi_task_8RI_NIST_midpolar_full"
    if not pagtn_mtl_features.is_dir() or not (pagtn_mtl_features / "0.pt").is_file():
        raise FileNotFoundError(pagtn_mtl_features)
    for task in INTERNAL_TASK_ORDER:
        feature_dir = pagtn / "data" / "featurized" / "single-tasks" / f"{task}_single_task"
        if not feature_dir.is_dir() or not (feature_dir / "0.pt").is_file():
            raise FileNotFoundError(feature_dir)
    deep_mtl = deep / "data" / "processed" / "gcri_mtl_graphs"
    mtl_manifest = json.loads((deep_mtl / "manifest.json").read_text(encoding="utf-8"))
    if mtl_manifest.get("csv_sha256") != DATASET_SHA256 or not (deep_mtl / "graphs.bin").is_file():
        raise RuntimeError("DeepGCN MTL graph cache is stale or absent")
    for task in INTERNAL_TASK_ORDER:
        cache = deep / "data" / "processed" / "gcri_graphs" / task
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        csv_path = pagtn / "data" / "single-tasks-8task-full" / f"{task}_single_task.csv"
        if manifest.get("csv_sha256") != sha256(csv_path) or not (cache / "graphs.bin").is_file():
            raise RuntimeError(f"DeepGCN {task} graph cache is stale or absent")

    with args.run_manifest.resolve().open(newline="", encoding="utf-8") as handle:
        run_rows = list(csv.DictReader(handle))
    if len(run_rows) != 180 or len({row["run_key"] for row in run_rows}) != 180:
        raise RuntimeError("Production run manifest must contain 180 unique runs")
    result = {
        "status": "PASS", "protocol": PROTOCOL_TAG,
        "fixed_config_sha256": sha256(args.fixed_config.resolve()),
        "candidate_source_sha256": sha256(args.candidate_source.resolve()),
        "dataset_sha256": DATASET_SHA256,
        "primary_split_sha256": sha256(args.primary_split.resolve()),
        "morgan_split_sha256": sha256(args.cluster_split.resolve()),
        "seeds": list(FINAL_SEEDS), "run_count": len(run_rows),
        "endpoint_splits": endpoint_audit,
    }
    destination = args.output.resolve(); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
