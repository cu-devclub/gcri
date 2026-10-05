#!/usr/bin/env python
"""Gate production LOTO runs behind CPU preflight, smoke, and one canary."""

import argparse
import json
from pathlib import Path

MARKERS = ("CPU_PREFLIGHT_PASS", "GPU_SMOKE_PASS", "REAL_CANARY_PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/task_transfer_outer_cv_v2/preflight"))
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    markers = {name: (args.root.resolve() / name).is_file() for name in MARKERS}
    status = "READY" if all(markers.values()) else "PENDING"
    print(json.dumps({"status": status, "markers": markers}, indent=2))
    if args.require_ready and status != "READY":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
