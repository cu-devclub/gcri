#!/usr/bin/env python
"""Derive endpoint-specific STL manifests from one combined-dataset split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from protocol import DATASET_SHA256, INTERNAL_TASK_ORDER, sha256


def verify_partition(fold: dict, total_rows: int) -> dict[str, list[int]]:
    parts = {
        "inner_train": list(map(int, fold["inner_train_row_ids"])),
        "inner_val": list(map(int, fold["inner_val_row_ids"])),
        "outer_test": list(map(int, fold["outer_test_row_ids"])),
    }
    sets = {name: set(values) for name, values in parts.items()}
    if any(len(parts[name]) != len(sets[name]) for name in parts):
        raise RuntimeError("Duplicate combined row IDs within a partition")
    if sets["inner_train"] & sets["inner_val"] or sets["inner_train"] & sets["outer_test"] or sets["inner_val"] & sets["outer_test"]:
        raise RuntimeError("Combined partitions overlap")
    if set.union(*sets.values()) != set(range(total_rows)):
        raise RuntimeError("Combined partitions do not cover the dataset")
    return parts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheme", choices=("primary", "morgan_cluster"), required=True)
    parser.add_argument("--mtl-csv", type=Path, required=True)
    parser.add_argument("--mtl-split", type=Path, required=True)
    parser.add_argument("--single-task-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    mtl_csv = args.mtl_csv.resolve()
    split_path = args.mtl_split.resolve()
    if sha256(mtl_csv) != DATASET_SHA256:
        raise RuntimeError("Combined dataset hash differs from the protocol")
    frame = pd.read_csv(mtl_csv).reset_index(drop=True)
    required = {"inchi", *INTERNAL_TASK_ORDER}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Combined dataset lacks columns: {sorted(missing)}")
    if frame["inchi"].isna().any() or frame["inchi"].duplicated().any():
        raise ValueError("Combined-dataset InChI values must be complete and unique")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split.get("dataset_sha256") != DATASET_SHA256:
        raise RuntimeError("Combined split refers to a different dataset")
    if tuple(split.get("task_order", ())) != INTERNAL_TASK_ORDER:
        raise RuntimeError("Combined split task order differs from tensor order")
    if split.get("total_rows") != len(frame) or len(split.get("folds", [])) != 5:
        raise RuntimeError("Combined split row/fold count mismatch")
    combined_folds = [verify_partition(fold, len(frame)) for fold in split["folds"]]
    inchi_to_mtl = {str(value): index for index, value in enumerate(frame["inchi"])}

    output = args.output_root.resolve() / args.scheme / "single_tasks"
    output.mkdir(parents=True, exist_ok=True)
    audit: dict[str, object] = {
        "schema": "gcri_fixed_structural_endpoint_split_audit_v1",
        "scheme": args.scheme,
        "combined_csv_sha256": sha256(mtl_csv),
        "combined_split_sha256": sha256(split_path),
        "tasks": {},
    }
    for task in INTERNAL_TASK_ORDER:
        endpoint_csv = args.single_task_root.resolve() / f"{task}_single_task.csv"
        endpoint = pd.read_csv(endpoint_csv).reset_index(drop=True)
        if "inchi" not in endpoint or endpoint["inchi"].isna().any() or endpoint["inchi"].duplicated().any():
            raise ValueError(f"{task}: endpoint InChI values must be complete and unique")
        endpoint_inchi = endpoint["inchi"].astype(str).tolist()
        try:
            endpoint_to_mtl = [inchi_to_mtl[value] for value in endpoint_inchi]
        except KeyError as exc:
            raise RuntimeError(f"{task}: endpoint molecule is absent from combined data") from exc
        expected_mtl_ids = set(frame.index[frame[task].astype(int) == 1].tolist())
        if set(endpoint_to_mtl) != expected_mtl_ids or len(endpoint_to_mtl) != len(expected_mtl_ids):
            raise RuntimeError(f"{task}: endpoint CSV does not match combined availability mask")
        mtl_to_endpoint = {mtl_id: endpoint_id for endpoint_id, mtl_id in enumerate(endpoint_to_mtl)}
        folds = []
        for fold_index, combined in enumerate(combined_folds):
            derived = {
                name: sorted(mtl_to_endpoint[row_id] for row_id in row_ids if row_id in mtl_to_endpoint)
                for name, row_ids in combined.items()
            }
            sets = {name: set(values) for name, values in derived.items()}
            if set.union(*sets.values()) != set(range(len(endpoint))) or any(
                sets[left] & sets[right]
                for left, right in (("inner_train", "inner_val"), ("inner_train", "outer_test"), ("inner_val", "outer_test"))
            ):
                raise RuntimeError(f"{task} fold {fold_index}: invalid derived partitions")
            folds.append({
                "fold": fold_index,
                "inner_train_row_ids": derived["inner_train"],
                "inner_val_row_ids": derived["inner_val"],
                "outer_test_row_ids": derived["outer_test"],
                "inner_train_count": len(derived["inner_train"]),
                "inner_val_count": len(derived["inner_val"]),
                "outer_test_count": len(derived["outer_test"]),
            })
        payload = {
            "schema": "gcri_fixed_structural_endpoint_nested_k5_v1",
            "scheme": args.scheme,
            "task": task,
            "n_splits": 5,
            "total_rows": len(endpoint),
            "single_task_csv": str(endpoint_csv),
            "single_task_csv_sha256": sha256(endpoint_csv),
            "combined_dataset_sha256": DATASET_SHA256,
            "combined_split_sha256": sha256(split_path),
            "mapping": "endpoint row IDs mapped by unique InChI to combined-dataset row IDs",
            "folds": folds,
        }
        destination = output / f"{task}_fixed_{args.scheme}_k5.json"
        destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        audit["tasks"][task] = {
            "rows": len(endpoint),
            "csv_sha256": sha256(endpoint_csv),
            "manifest": str(destination),
            "manifest_sha256": sha256(destination),
            "partition_counts": [
                {key: fold[key] for key in ("fold", "inner_train_count", "inner_val_count", "outer_test_count")}
                for fold in folds
            ],
        }
    (output.parent / "endpoint_split_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
