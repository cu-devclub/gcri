#!/usr/bin/env python
"""Create a reproducible group-stratified, task-balanced Optuna split."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv", default="data/multi_task_8RI_NIST_midpolar_full.csv"
    )
    parser.add_argument(
        "--output", default="data/splits/optuna_8task_full_80_20_seed72.json"
    )
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--candidate-splits", type=int, default=2000)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_path = Path(args.output)
    df = pd.read_csv(csv_path).reset_index(drop=True)
    masks = df[list(TASK_ORDER)].to_numpy(dtype=np.int16)
    totals = masks.sum(axis=0)
    targets = args.val_fraction * totals

    splitter = StratifiedShuffleSplit(
        n_splits=args.candidate_splits,
        test_size=args.val_fraction,
        random_state=args.seed,
    )
    best = None
    for candidate, (train_idx, val_idx) in enumerate(
        splitter.split(np.zeros(len(df)), df["stratify_group"])
    ):
        val_counts = masks[val_idx].sum(axis=0)
        standardized = np.abs(val_counts - targets) / np.sqrt(
            np.maximum(targets * (1.0 - args.val_fraction), 1.0)
        )
        # Preserve all tasks while giving extra importance to the two sparse MP tasks.
        score = float(
            standardized[:6].mean()
            + 2.0 * standardized[6:].mean()
            + standardized.max()
        )
        tie_break = (
            score,
            abs(int(val_counts[6]) - round(targets[6]))
            + abs(int(val_counts[7]) - round(targets[7])),
            candidate,
        )
        if best is None or tie_break < best[0]:
            best = (tie_break, candidate, train_idx, val_idx, val_counts)

    _, candidate, train_idx, val_idx, val_counts = best
    payload = {
        "dataset": str(csv_path),
        "dataset_sha256": sha256_file(csv_path),
        "strategy": "best of group-stratified candidate splits, balanced on 8 task masks",
        "seed": args.seed,
        "candidate_splits": args.candidate_splits,
        "selected_candidate": candidate,
        "val_fraction": args.val_fraction,
        "task_order": list(TASK_ORDER),
        "total_label_counts": dict(zip(TASK_ORDER, map(int, totals))),
        "train_label_counts": dict(zip(TASK_ORDER, map(int, totals - val_counts))),
        "val_label_counts": dict(zip(TASK_ORDER, map(int, val_counts))),
        "folds": [
            {
                "fold": 0,
                "train_row_ids": sorted(map(int, train_idx)),
                "val_row_ids": sorted(map(int, val_idx)),
            }
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print("Saved", output_path)
    print("Selected candidate", candidate)
    print("Train rows", len(train_idx), "Validation rows", len(val_idx))
    print("Validation labels", payload["val_label_counts"])


if __name__ == "__main__":
    main()
