#!/usr/bin/env python
"""Audit exact outer-test to inner-training similarity for cluster folds."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from scaffold_feasibility import DISPLAY, DISPLAY_ORDER, TASKS


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summary(values: np.ndarray) -> dict[str, float | int]:
    if not len(values):
        raise ValueError("Cannot summarize an empty similarity array")
    quantiles = np.quantile(values, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0])
    return {
        "n": int(len(values)),
        "mean": float(np.mean(values)),
        "minimum": float(quantiles[0]),
        "p05": float(quantiles[1]),
        "p25": float(quantiles[2]),
        "median": float(quantiles[3]),
        "p75": float(quantiles[4]),
        "p95": float(quantiles[5]),
        "maximum": float(quantiles[6]),
        "fraction_ge_0_8": float(np.mean(values >= 0.8)),
        "fraction_ge_0_9": float(np.mean(values >= 0.9)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument(
        "--assignments", type=Path, default=None,
        help="Optional chemical-cluster assignment file for disjointness checks.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--progress-interval", type=int, default=1000)
    args = parser.parse_args()

    csv_path = args.csv.resolve()
    split_path = args.split.resolve()
    assignment_path = args.assignments.resolve() if args.assignments else None
    split = json.loads(split_path.read_text())
    if split["dataset_sha256"] != sha256(csv_path):
        raise RuntimeError("Dataset/split hash mismatch")
    frame = pd.read_csv(csv_path).reset_index(drop=True)
    if len(frame) != split["total_rows"]:
        raise RuntimeError("Dataset and split lengths differ")
    assignments = None
    if assignment_path is not None:
        assignments = pd.read_csv(assignment_path).sort_values("row_id")
        if len(assignments) != len(frame):
            raise RuntimeError("Dataset and assignment lengths differ")
        if not np.array_equal(
            assignments["row_id"].to_numpy(), np.arange(len(frame))
        ):
            raise RuntimeError("Chemical-cluster assignment row IDs are not contiguous")

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False, countSimulation=False
    )
    fingerprints = []
    for row_id, smiles in enumerate(frame["smiles"].astype(str)):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row_id}: {smiles}")
        fingerprints.append(generator.GetFingerprint(molecule))
        if (row_id + 1) % 5000 == 0:
            print(f"Fingerprints: {row_id + 1}/{len(frame)}", flush=True)

    nearest_similarity = np.full(len(frame), np.nan, dtype=np.float32)
    nearest_row_id = np.full(len(frame), -1, dtype=np.int64)
    outer_fold_by_row = np.full(len(frame), -1, dtype=np.int8)
    fold_summaries = []
    started = time.perf_counter()
    for fold in split["folds"]:
        fold_id = int(fold["fold"])
        train_ids = np.asarray(fold["inner_train_row_ids"], dtype=np.int64)
        test_ids = np.asarray(fold["outer_test_row_ids"], dtype=np.int64)
        train_fingerprints = [fingerprints[row_id] for row_id in train_ids]
        outer_fold_by_row[test_ids] = fold_id
        for offset, test_id in enumerate(test_ids, start=1):
            similarities = DataStructs.BulkTanimotoSimilarity(
                fingerprints[test_id], train_fingerprints
            )
            local_index = int(np.argmax(similarities))
            nearest_similarity[test_id] = float(similarities[local_index])
            nearest_row_id[test_id] = int(train_ids[local_index])
            if offset % args.progress_interval == 0 or offset == len(test_ids):
                print(
                    f"Fold {fold_id}: {offset}/{len(test_ids)} test molecules; "
                    f"elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
        fold_summaries.append({
            "fold": fold_id,
            **summary(nearest_similarity[test_ids]),
        })

    if np.isnan(nearest_similarity).any() or np.any(nearest_row_id < 0):
        raise RuntimeError("Similarity calculation did not cover every molecule")
    cluster_ids = None
    if assignments is not None:
        cluster_ids = assignments["chemical_cluster_id"].to_numpy(dtype=np.int64)
        if np.any(cluster_ids == cluster_ids[nearest_row_id]):
            raise RuntimeError(
                "A test molecule's nearest training neighbor shares its cluster"
            )

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    result = frame.loc[:, ["inchi", "smiles"]].copy()
    result.insert(0, "row_id", np.arange(len(frame)))
    result["outer_fold"] = outer_fold_by_row
    result["nearest_inner_training_row_id"] = nearest_row_id
    if cluster_ids is not None:
        result["chemical_cluster_id"] = cluster_ids
        result["nearest_inner_training_cluster_id"] = cluster_ids[nearest_row_id]
    result["nearest_inner_training_tanimoto"] = nearest_similarity
    result.to_csv(output / "nearest_inner_training_similarity.csv", index=False)

    labels = frame.loc[:, TASKS].to_numpy(dtype=np.int8)
    endpoint_rows = []
    for task_index, task in enumerate(TASKS):
        for fold_id in range(5):
            selected = np.flatnonzero(
                (labels[:, task_index] == 1) & (outer_fold_by_row == fold_id)
            )
            endpoint_rows.append({
                "endpoint": DISPLAY[task],
                "fold": fold_id,
                **summary(nearest_similarity[selected]),
            })
    endpoint_frame = pd.DataFrame(endpoint_rows)
    endpoint_frame["endpoint"] = pd.Categorical(
        endpoint_frame["endpoint"],
        categories=[DISPLAY[task] for task in DISPLAY_ORDER],
        ordered=True,
    )
    endpoint_frame.sort_values(["endpoint", "fold"]).to_csv(
        output / "endpoint_fold_similarity_summary.csv", index=False
    )
    pd.DataFrame(fold_summaries).to_csv(
        output / "fold_similarity_summary.csv", index=False
    )
    audit = {
        "schema": "gcri_chemical_cluster_similarity_audit_v1",
        "dataset_sha256": sha256(csv_path),
        "split_sha256": sha256(split_path),
        "assignment_sha256": (
            sha256(assignment_path) if assignment_path is not None else None
        ),
        "fingerprint": "Morgan radius 2, 2048 bits, chirality off",
        "reference_submitted_median_training_pool_similarity": 0.889,
        "comparison_pool": "fold-specific inner-training molecules only",
        "overall": summary(nearest_similarity),
        "by_fold": fold_summaries,
        "verified_no_cluster_overlap_with_nearest_training_neighbor": (
            True if assignment_path is not None else None
        ),
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

