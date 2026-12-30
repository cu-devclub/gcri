#!/usr/bin/env python
"""Build the data-only matched LOTO plan from frozen PAGTN selections."""

from __future__ import annotations

import argparse
from pathlib import Path

from protocol import (
    ARMS, DATASET_SHA256, DISPLAY_ORDER, PRIMARY_SPLIT_SHA256, PROTOCOL, SEEDS,
    _load_reference, atomic_json, build_case, key_for, load_case, load_manifest,
    load_primary_splits, package_paths, read_json, read_label_masks, require, sha256,
    weights_for,
)


def write_immutable(path, payload):
    if path.exists():
        require(read_json(path) == payload, f"Existing prepared record differs: {path}")
    else:
        atomic_json(path, payload)


def prepare(nested_manifest, output):
    nested_manifest = Path(nested_manifest).resolve()
    output = Path(output).resolve()
    nested, selections, model_source, rng_source = _load_reference(nested_manifest)
    masks = read_label_masks(nested["dataset"])
    primary = load_primary_splits(nested["combined_split"])
    sources = {str(p): sha256(p) for p in (*package_paths(), Path(model_source), Path(rng_source))}

    cases, runs = [], []
    for omitted in DISPLAY_ORDER:
        for fold, original in enumerate(primary):
            parts, counts, removed = build_case(masks, original, omitted)
            case_index = len(cases)
            split = output / "splits" / f"{omitted}_fold_{fold}.json"
            write_immutable(split, {
                "protocol": PROTOCOL, "case_index": case_index,
                "omitted": omitted, "fold": fold, **parts,
            })
            cases.append({
                "case_index": case_index, "omitted": omitted, "fold": fold,
                "split": str(split), "split_sha256": sha256(split),
                "counts": counts, "sizes": {part: len(ids) for part, ids in parts.items()},
                "removed_zero_retained_labels": removed,
            })
            settings = selections[fold]
            for seed in SEEDS:
                for arm in ARMS:
                    runs.append({
                        "run_index": len(runs), "case_index": case_index,
                        "omitted": omitted, "fold": fold, "seed": seed, "arm": arm,
                        "run_key": key_for(omitted, fold, seed, arm),
                        **settings, "weights": weights_for(settings["params"], omitted, arm),
                    })
    manifest_path = output / "manifest.json"
    write_immutable(manifest_path, {
        "protocol": PROTOCOL,
        "dataset": nested["dataset"], "dataset_sha256": DATASET_SHA256,
        "combined_split": nested["combined_split"], "combined_split_sha256": PRIMARY_SPLIT_SHA256,
        "nested_manifest": str(nested_manifest), "nested_manifest_sha256": sha256(nested_manifest),
        "model_source": model_source, "rng_source": rng_source,
        "sources": sources, "cases": cases, "runs": runs,
    })
    manifest = load_manifest(manifest_path)
    for case in manifest["cases"]:
        load_case(manifest, case)
    return manifest_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nested-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = prepare(args.nested_manifest, args.output)
    print(f"Prepared {path} | 40 matched pools | 240 fresh fits | SHA-256 {sha256(path)}")


if __name__ == "__main__":
    main()
