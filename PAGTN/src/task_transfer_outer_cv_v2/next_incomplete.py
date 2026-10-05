#!/usr/bin/env python
"""Return the next incomplete corrected LOTO fold for a serial GPU lane."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from protocol import DATASET_SHA256, DISPLAY_ORDER, PROTOCOL, SPLIT_SHA256


def valid(directory: Path, task: str, fold: int) -> bool:
    paths = (
        directory / "COMPLETE.json",
        directory / "outer_test_metrics.json",
        directory / "outer_test_predictions_labeled.csv",
        directory / "outer_test_predictions_all_tasks.csv",
    )
    if not all(path.is_file() and path.stat().st_size > 0 for path in paths):
        return False
    try:
        marker = json.loads(paths[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        marker.get("status") == "COMPLETE"
        and marker.get("protocol") == PROTOCOL
        and marker.get("omitted_task") == task
        and marker.get("fold") == fold
        and marker.get("dataset_sha256") == DATASET_SHA256
        and marker.get("split_sha256") == SPLIT_SHA256
        and marker.get("outer_test_used_for_model_selection") is False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/task_transfer_outer_cv_v2"))
    parser.add_argument("--lane", type=int, default=0)
    parser.add_argument("--lanes", type=int, default=1)
    args = parser.parse_args()
    if args.lanes < 1:
        raise ValueError("--lanes must be at least one")
    if not 0 <= args.lane < args.lanes:
        raise ValueError("--lane must satisfy 0 <= lane < lanes")

    candidates = [
        (task, fold)
        for task in DISPLAY_ORDER
        for fold in range(5)
    ]
    for index, (task, fold) in enumerate(candidates):
        if index % args.lanes != args.lane:
            continue
        if not valid(args.root / f"minus_{task}" / f"fold{fold}", task, fold):
            print(task, fold)
            return


if __name__ == "__main__":
    main()
