#!/usr/bin/env python
"""Derive endpoint-specific Optuna splits from the fixed MTL 80/20 split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--combined-csv", default="data/multi_task_8RI_NIST_midpolar_full.csv"
    )
    parser.add_argument(
        "--mtl-split", default="data/splits/optuna_8task_full_80_20_seed72.json"
    )
    parser.add_argument("--single-task-dir", default="data/single-tasks-8task-full")
    parser.add_argument("--output-dir", default="data/splits/single_tasks_8task_optuna")
    args = parser.parse_args()

    combined_path = Path(args.combined_csv)
    mtl_split_path = Path(args.mtl_split)
    single_dir = Path(args.single_task_dir)
    output_dir = Path(args.output_dir)

    combined = pd.read_csv(combined_path).reset_index(drop=True)
    if combined["inchi"].duplicated().any():
        raise ValueError("Combined dataset contains duplicate InChIs.")
    combined_hash = sha256_file(combined_path)
    with mtl_split_path.open("r", encoding="utf-8") as handle:
        mtl_split = json.load(handle)
    if mtl_split.get("dataset_sha256") != combined_hash:
        raise ValueError("MTL split dataset hash does not match the combined CSV.")
    if mtl_split.get("task_order") != list(TASK_ORDER):
        raise ValueError("MTL split task order does not match the eight-task order.")
    if len(mtl_split.get("folds", [])) != 1:
        raise ValueError("Expected the fixed one-fold Optuna 80/20 cache.")

    mtl_fold = mtl_split["folds"][0]
    mtl_train = set(map(int, mtl_fold["train_row_ids"]))
    mtl_val = set(map(int, mtl_fold["val_row_ids"]))
    if mtl_train & mtl_val:
        raise ValueError("MTL Optuna train/validation row IDs overlap.")

    inchi_to_combined_id = pd.Series(
        combined.index.to_numpy(), index=combined["inchi"]
    ).to_dict()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for task in TASK_ORDER:
        csv_path = single_dir / f"{task}_single_task.csv"
        task_df = pd.read_csv(csv_path).reset_index(drop=True)
        required = {"inchi", "compound_name", "smiles", "ri", "group", "stratify_group"}
        missing = sorted(required - set(task_df.columns))
        if missing:
            raise ValueError(f"{task}: missing columns {missing}")
        if task_df["inchi"].duplicated().any() or task_df["inchi"].isna().any():
            raise ValueError(f"{task}: invalid or duplicate InChI values.")

        combined_ids = task_df["inchi"].map(inchi_to_combined_id)
        if combined_ids.isna().any():
            raise ValueError(f"{task}: single-task InChI is absent from combined data.")
        combined_ids = combined_ids.astype(int)
        expected_values = combined.loc[combined_ids, f"{task}_value"].to_numpy(float)
        actual_values = task_df["ri"].to_numpy(float)
        if not np.allclose(actual_values, expected_values, rtol=0.0, atol=1e-9):
            raise ValueError(f"{task}: RI values differ from the combined dataset.")
        if not combined.loc[combined_ids, task].eq(1).all():
            raise ValueError(f"{task}: an exported row has a zero combined-data mask.")

        train_row_ids = task_df.index[combined_ids.isin(mtl_train)].astype(int).tolist()
        val_row_ids = task_df.index[combined_ids.isin(mtl_val)].astype(int).tolist()
        if len(train_row_ids) + len(val_row_ids) != len(task_df):
            raise RuntimeError(f"{task}: MTL split does not cover every task molecule.")
        if set(train_row_ids) & set(val_row_ids):
            raise RuntimeError(f"{task}: single-task train/validation overlap.")

        payload = {
            "task": task,
            "strategy": "filter the fixed MTL Optuna 80/20 split by endpoint mask",
            "seed": mtl_split["seed"],
            "single_task_csv": str(csv_path),
            "single_task_csv_sha256": sha256_file(csv_path),
            "combined_csv": str(combined_path),
            "combined_csv_sha256": combined_hash,
            "source_mtl_split": str(mtl_split_path),
            "source_mtl_split_sha256": sha256_file(mtl_split_path),
            "total_rows": len(task_df),
            "train_rows": len(train_row_ids),
            "val_rows": len(val_row_ids),
            "folds": [
                {
                    "fold": 0,
                    "train_row_ids": train_row_ids,
                    "val_row_ids": val_row_ids,
                    "train_combined_row_ids": combined_ids.iloc[train_row_ids].tolist(),
                    "val_combined_row_ids": combined_ids.iloc[val_row_ids].tolist(),
                }
            ],
        }
        output_path = output_dir / f"{task}_optuna_80_20_seed72.json"
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        summary_rows.append(
            {
                "task": task,
                "total_rows": len(task_df),
                "train_rows": len(train_row_ids),
                "val_rows": len(val_row_ids),
                "single_task_csv_sha256": payload["single_task_csv_sha256"],
                "split_path": str(output_path),
                "split_sha256": sha256_file(output_path),
            }
        )
        print(
            f"{task}: total={len(task_df)} train={len(train_row_ids)} "
            f"validation={len(val_row_ids)} saved={output_path}"
        )

    summary = pd.DataFrame(summary_rows)
    summary_path = output_dir / "single_task_optuna_split_summary.csv"
    summary.to_csv(summary_path, index=False)
    print("Saved", summary_path)


if __name__ == "__main__":
    main()
