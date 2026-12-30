#!/usr/bin/env python
"""Write a completion manifest only after all 180 fixed runs validate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from protocol import PROTOCOL_TAG, sha256


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--status-json", type=Path, required=True)
    parser.add_argument("--fixed-config", type=Path, required=True)
    parser.add_argument("--run-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.status_json.resolve().read_text(encoding="utf-8"))
    if report.get("protocol") != PROTOCOL_TAG or not report.get("ready_to_aggregate"):
        raise RuntimeError("Fixed runs are not complete and valid")
    payload = {
        "protocol": PROTOCOL_TAG, "status": "COMPLETE", "validated_runs": 180,
        "fixed_config_sha256": sha256(args.fixed_config.resolve()),
        "run_manifest_sha256": sha256(args.run_manifest.resolve()),
        "status_sha256": sha256(args.status_json.resolve()),
    }
    destination = args.output.resolve(); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
