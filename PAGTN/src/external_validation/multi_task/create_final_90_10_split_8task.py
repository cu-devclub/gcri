#!/usr/bin/env python
"""Create the fixed 90/10 split for final eight-task PAGTN training."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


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


def label_counts(frame: pd.DataFrame, row_ids) -> dict:
    subset = frame.iloc[list(row_ids)]
    return {task: int(subset[task].sum()) for task in TASK_ORDER}


def validate_dataframe(frame: pd.DataFrame, csv_path: Path) -> None:
    required = {"stratify_group", *TASK_ORDER}
    required.update(f"{task}_value" for task in TASK_ORDER)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    if frame["stratify_group"].isna().any():
        raise ValueError("stratify_group contains missing values.")
    for task in TASK_ORDER:
        mask = pd.to_numeric(frame[task], errors="raise")
        if not mask.isin([0, 1]).all():
            raise ValueError(f"{task} contains values other than 0 and 1.")
        target = pd.to_numeric(frame[f"{task}_value"], errors="coerce")
        if (mask.eq(1) & target.isna()).any():
            raise ValueError(f"{task} has masked-in missing targets.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="data/multi_task_8RI_NIST_midpolar_no_external_duplicates.csv",
    )
    parser.add_argument(
        "--output",
        default="data/splits/mtl8_no_external_duplicates_90_10_seed72.json",
    )
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_path = Path(args.output)
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1.")

    frame = pd.read_csv(csv_path).reset_index(drop=True)
    validate_dataframe(frame, csv_path)
    row_ids = list(range(len(frame)))
    train_ids, val_ids = train_test_split(
        row_ids,
        test_size=args.val_fraction,
        random_state=args.seed,
        stratify=frame["stratify_group"],
        shuffle=True,
    )
    train_ids = sorted(map(int, train_ids))
    val_ids = sorted(map(int, val_ids))

    if set(train_ids) & set(val_ids):
        raise RuntimeError("Generated train and validation sets overlap.")
    if sorted(train_ids + val_ids) != row_ids:
        raise RuntimeError("Generated split does not cover every dataset row exactly once.")

    total_counts = label_counts(frame, row_ids)
    train_counts = label_counts(frame, train_ids)
    val_counts = label_counts(frame, val_ids)
    zero_val = [task for task, count in val_counts.items() if count == 0]
    if zero_val:
        raise RuntimeError(f"Validation split has no labels for: {zero_val}")

    payload = {
        "schema_version": 1,
        "split_type": "final_90_10",
        "dataset_csv": str(csv_path),
        "dataset_sha256": sha256_file(csv_path),
        "total_rows": len(frame),
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "stratify_column": "stratify_group",
        "task_order": list(TASK_ORDER),
        "total_label_counts": total_counts,
        "folds": [{
            "fold_idx": 0,
            "train_row_ids": train_ids,
            "val_row_ids": val_ids,
            "train_label_counts": train_counts,
            "val_label_counts": val_counts,
        }],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2) + "\n"
    if output_path.exists():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing != payload:
            raise FileExistsError(
                f"Refusing to replace a different split: {output_path}"
            )
        print(f"Split already exists and is identical: {output_path}")
    else:
        output_path.write_text(rendered, encoding="utf-8")
        print(f"Created: {output_path}")

    print(f"Dataset SHA-256: {payload['dataset_sha256']}")
    print(f"Rows: total={len(frame):,}, train={len(train_ids):,}, val={len(val_ids):,}")
    print("Training label counts:", train_counts)
    print("Validation label counts:", val_counts)


if __name__ == "__main__":
    main()
