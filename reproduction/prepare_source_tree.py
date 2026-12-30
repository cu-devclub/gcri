"""Check the manuscript source and restore its original package layout."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


REPO = Path(__file__).resolve().parents[1]
RECORDS = REPO / "prediction_resource/nested_cv_reproducibility"


def verify_file(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Source checksum differs for {path.relative_to(REPO)}")


def verify_reported_selections():
    studies = defaultdict(list)
    with (RECORDS / "candidate_validation_scores.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            study = tuple(row[key] for key in ("backbone", "mode", "endpoint", "outer_fold"))
            studies[study].append(row)
    if len(studies) != 90:
        raise ValueError("Expected 90 model-and-fold studies")
    for key, rows in studies.items():
        if len(rows) != 10 or {int(row["candidate_id"]) for row in rows} != set(range(10)):
            raise ValueError(f"Incomplete candidate set in {key}")
        selected = [float(row["inner_validation_mae"]) for row in rows if row["selected"] == "1"]
        if selected != [min(float(row["inner_validation_mae"]) for row in rows)]:
            raise ValueError(f"Selected configuration is not an inner-validation minimum in {key}")
    with (RECORDS / "matched_loto_fold_configurations.csv").open(newline="", encoding="utf-8") as stream:
        loto = list(csv.DictReader(stream))
    if len(loto) != 5 or {row["outer_fold"] for row in loto} != set("01234"):
        raise ValueError("Expected a matched LOTO configuration for each outer fold")
    for row in loto:
        key = ("PAGTN", "MTL", "All eight", row["outer_fold"])
        selected = next(r["candidate_id"] for r in studies[key] if r["selected"] == "1")
        if selected != row["selected_pagtn_mtl_candidate_id"]:
            raise ValueError(f"Matched LOTO configuration differs in fold {row['outer_fold']}")
    print("Verified 900 validation scores, 90 selections and five matched LOTO configurations.")


def checked_sources():
    records = json.loads(Path(__file__).with_name("source_layout.json").read_text(encoding="utf-8"))
    copies = {}
    for row in records:
        source = (REPO / row["public_path"]).resolve(strict=True)
        target = Path(row["working_path"])
        if not source.is_relative_to(REPO) or target.is_absolute() or ".." in target.parts or target in copies:
            raise ValueError("Unexpected source path in the layout manifest")
        verify_file(source, row["sha256"])
        copies[target] = source
    return copies


def materialize(copies, destination):
    destination = destination.expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new destination directory: {destination}")
    with TemporaryDirectory(dir=destination.parent) as temporary:
        workspace = Path(temporary) / "workspace"
        workspace.mkdir()
        for relative, source in copies.items():
            target = workspace / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        workspace.rename(destination)
    print(f"Restored {len(copies)} files to {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, nargs="?", help="Optional new workspace")
    args = parser.parse_args()
    copies = checked_sources()
    verify_reported_selections()
    print(f"Verified {len(copies)} source and configuration files.")
    if args.destination is not None:
        materialize(copies, args.destination)


if __name__ == "__main__":
    main()
