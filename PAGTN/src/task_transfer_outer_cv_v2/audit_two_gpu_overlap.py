#!/usr/bin/env python
"""Verify that the two official LOTO reliability folds ran concurrently."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--mode", choices=("array", "steps"), default="array")
    parser.add_argument(
        "--marker-root",
        type=Path,
        default=Path("outputs/task_transfer_outer_cv_v2/preflight"),
    )
    args = parser.parse_args()
    root = args.marker_root.resolve()
    required = [root / f"TWO_GPU_OVERLAP_{lane}_PASS" for lane in range(2)]
    if not all(path.is_file() for path in required):
        raise RuntimeError("Both two-GPU reliability markers are required")

    command = ["sacct", "-j", args.job_id]
    if args.mode == "array":
        command.append("-X")
        expected = {f"{args.job_id}_0", f"{args.job_id}_1"}
    else:
        expected = {f"{args.job_id}.0", f"{args.job_id}.1"}
    command.extend([
        "--noheader", "--parsable2", "--format=JobIDRaw,State,Start,End",
    ])
    rows = {}
    for attempt in range(12):
        rows = {}
        for raw in subprocess.check_output(command, text=True).splitlines():
            fields = raw.split("|")
            if len(fields) < 4:
                continue
            job_id, state, start, end = fields[:4]
            if job_id in expected:
                rows[job_id] = {"state": state, "start": start, "end": end}
        if set(rows) == expected:
            break
        if attempt < 11:
            time.sleep(5)
    if set(rows) != expected:
        raise RuntimeError(f"Could not recover both array-task records: {rows}")
    if any(not row["state"].startswith("COMPLETED") for row in rows.values()):
        raise RuntimeError(f"Two-GPU reliability tasks did not both complete: {rows}")

    first, second = (rows[f"{args.job_id}_{lane}"] for lane in range(2))
    overlap_seconds = (
        min(parse_timestamp(first["end"]), parse_timestamp(second["end"]))
        - max(parse_timestamp(first["start"]), parse_timestamp(second["start"]))
    ).total_seconds()
    if overlap_seconds <= 0:
        raise RuntimeError(f"Reliability tasks did not overlap in time: {rows}")

    payload = {
        "status": "PASS",
        "job_id": args.job_id,
        "mode": args.mode,
        "overlap_seconds": overlap_seconds,
        "array_tasks": rows,
    }
    (root / "two_gpu_overlap_audit.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (root / "TWO_GPU_OVERLAP_PASS").touch()
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
