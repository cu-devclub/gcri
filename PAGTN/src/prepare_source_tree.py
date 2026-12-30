"""Check the manuscript source and restore its original package layout."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


REPO = Path(__file__).resolve().parents[2]


def verify_file(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Source checksum differs for {path.relative_to(REPO)}")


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
    print(f"Verified {len(copies)} source and configuration files.")
    if args.destination is not None:
        materialize(copies, args.destination)


if __name__ == "__main__":
    main()
