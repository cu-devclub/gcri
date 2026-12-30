#!/usr/bin/env python
"""Report complete and remaining fixed-comparison runs without mutation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from protocol import PROTOCOL_TAG


def output_dir(root: Path, row: dict[str, str]) -> Path:
    target = row["task"] if row["mode"] == "stl" else "ALL"
    return root / row["scheme"] / row["backbone"] / row["mode"] / target / f"fold_{row['fold']}" / f"seed_{row['seed']}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with args.run_manifest.resolve().open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 180:
        raise RuntimeError("Expected 180 manifest rows")
    complete, remaining, invalid = [], [], []
    for row in rows:
        directory = output_dir(args.run_root.resolve(), row)
        metrics, predictions = directory / "metrics.json", directory / "outer_test_predictions.csv"
        if metrics.is_file() and predictions.is_file():
            try:
                payload = json.loads(metrics.read_text(encoding="utf-8"))
                if payload.get("protocol") != PROTOCOL_TAG or payload.get("run_key") != row["run_key"]:
                    raise ValueError("identity mismatch")
                complete.append(int(row["run_index"]))
            except Exception as exc:
                invalid.append({"run_index": int(row["run_index"]), "reason": str(exc)})
        else:
            remaining.append(int(row["run_index"]))
    report = {
        "protocol": PROTOCOL_TAG, "total": len(rows), "complete": len(complete),
        "remaining": len(remaining), "invalid": invalid,
        "complete_indices": complete, "remaining_indices": remaining,
        "ready_to_aggregate": len(complete) == 180 and not remaining and not invalid,
    }
    if args.output:
        destination = args.output.resolve(); destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if invalid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
