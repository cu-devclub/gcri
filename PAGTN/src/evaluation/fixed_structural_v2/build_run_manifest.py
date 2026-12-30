#!/usr/bin/env python
"""Create the immutable 180-run production manifest."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from protocol import FINAL_SEEDS, INTERNAL_TASK_ORDER, SPLIT_SCHEMES, run_key


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    index = 0
    for scheme in SPLIT_SCHEMES:
        for backbone in ("pagtn", "deepgcn"):
            targets = [("mtl", None), *(("stl", task) for task in INTERNAL_TASK_ORDER)]
            for mode, task in targets:
                for fold in range(5):
                    for seed in FINAL_SEEDS:
                        rows.append({
                            "run_index": index,
                            "run_key": run_key(backbone, scheme, mode, fold, seed, task),
                            "scheme": scheme,
                            "backbone": backbone,
                            "mode": mode,
                            "task": task or "ALL",
                            "fold": fold,
                            "seed": seed,
                        })
                        index += 1
    if len(rows) != 180 or len({row["run_key"] for row in rows}) != 180:
        raise RuntimeError("Expected 180 unique fixed-comparison runs")
    destination = args.output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {destination}")


if __name__ == "__main__":
    main()
