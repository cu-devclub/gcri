#!/usr/bin/env python
"""Audit combined-data masks and immutable tuning/CV partitions without training."""

import argparse
import json
from pathlib import Path

import pandas as pd

from gcri_mtl import TASK_LABEL_COUNTS, TASK_ORDER, paths, sha256, validate_partition


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-root", type=Path, default=Path("../PAGTN"))
    parser.add_argument("--cache-root", type=Path, default=Path("data/processed/gcri_mtl_graphs"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mtl/setup_audit.json"))
    args = parser.parse_args()
    item = paths(args.pagtn_root.resolve(), args.cache_root.resolve())
    frame = pd.read_csv(item["csv"])
    csv_hash = sha256(item["csv"])
    counts = tuple(int(pd.to_numeric(frame[task], errors="raise").sum()) for task in TASK_ORDER)
    errors = []
    if counts != TASK_LABEL_COUNTS:
        errors.append(f"label counts {counts} != expected {TASK_LABEL_COUNTS}")
    report = {
        "status": "PASS", "rows": len(frame), "labels": sum(counts),
        "task_order": list(TASK_ORDER), "task_label_counts": dict(zip(TASK_ORDER, counts)),
        "csv": str(item["csv"]), "csv_sha256": csv_hash, "splits": {},
    }
    for kind, folds_expected in (("tuning", 1), ("kfold", 5)):
        split_path = item[f"{kind}_split"]
        split = json.loads(split_path.read_text())
        if split.get("dataset_sha256") != csv_hash:
            errors.append(f"{kind}: dataset hash mismatch")
        if tuple(split.get("task_order", ())) != TASK_ORDER:
            errors.append(f"{kind}: task order mismatch")
        if len(split.get("folds", [])) != folds_expected:
            errors.append(f"{kind}: expected {folds_expected} folds")
        fold_rows = []
        all_valid = []
        for fold_index in range(len(split.get("folds", []))):
            train_ids, valid_ids = validate_partition(split, len(frame), fold_index=fold_index)
            val_counts = {task: int(frame.iloc[valid_ids][task].sum()) for task in TASK_ORDER}
            if any(value == 0 for value in val_counts.values()):
                errors.append(f"{kind} fold {fold_index}: endpoint without validation labels")
            fold_rows.append({"fold": fold_index, "train_rows": len(train_ids),
                              "validation_rows": len(valid_ids),
                              "validation_label_counts": val_counts})
            all_valid.extend(valid_ids)
        if kind == "kfold" and sorted(all_valid) != list(range(len(frame))):
            errors.append("kfold validation row IDs do not cover each row exactly once")
        report["splits"][kind] = {
            "path": str(split_path), "sha256": sha256(split_path), "folds": fold_rows,
        }
    if errors:
        report["status"] = "FAIL"
        report["errors"] = errors
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
