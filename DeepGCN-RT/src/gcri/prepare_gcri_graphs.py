#!/usr/bin/env python
"""Precompute original DeepGCN-RT molecular features for the eight GCRI tasks."""

import argparse
from pathlib import Path

from gcri_data import TASKS, prepare_task


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-root", type=Path, default=Path("../PAGTN"))
    parser.add_argument("--cache-root", type=Path, default=Path("data/processed/gcri_graphs"))
    parser.add_argument("--task", choices=(*TASKS, "all"), default="all")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    tasks = TASKS if args.task == "all" else (args.task,)
    for task in tasks:
        prepare_task(args.pagtn_root.resolve(), args.cache_root.resolve(), task, args.force)


if __name__ == "__main__":
    main()
