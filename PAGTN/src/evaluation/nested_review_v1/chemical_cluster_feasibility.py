#!/usr/bin/env python
"""Create and audit Morgan-fingerprint chemical-cluster-disjoint folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.SimDivFilters import rdSimDivPickers

from scaffold_feasibility import (
    DISPLAY,
    DISPLAY_ORDER,
    TASKS,
    greedy_group_folds,
    group_statistics,
    label_counts,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_fingerprints(smiles_values: list[str], radius: int, bits: int):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=bits,
        includeChirality=False,
        countSimulation=False,
    )
    fingerprints = []
    for index, smiles in enumerate(smiles_values):
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {index}: {smiles}")
        fingerprints.append(generator.GetFingerprint(molecule))
        if (index + 1) % 5000 == 0:
            print(f"Fingerprints: {index + 1}/{len(smiles_values)}", flush=True)
    return fingerprints


def maxmin_clusters(fingerprints, similarity_cutoff: float, seed: int):
    distance_threshold = 1.0 - similarity_cutoff
    picker = rdSimDivPickers.MaxMinPicker()
    picked, terminal_distance = picker.LazyBitVectorPickWithThreshold(
        fingerprints,
        len(fingerprints),
        len(fingerprints),
        distance_threshold,
        seed=seed,
    )
    center_row_ids = [int(value) for value in picked]
    if not center_row_ids:
        raise RuntimeError("MaxMin selection returned no cluster centers")
    center_fingerprints = [fingerprints[row_id] for row_id in center_row_ids]
    cluster_ids = np.full(len(fingerprints), -1, dtype=np.int32)
    center_similarities = np.zeros(len(fingerprints), dtype=np.float32)
    for row_id, fingerprint in enumerate(fingerprints):
        similarities = DataStructs.BulkTanimotoSimilarity(
            fingerprint, center_fingerprints
        )
        cluster_id = int(np.argmax(similarities))
        cluster_ids[row_id] = cluster_id
        center_similarities[row_id] = float(similarities[cluster_id])
        if (row_id + 1) % 5000 == 0:
            print(f"Assignments: {row_id + 1}/{len(fingerprints)}", flush=True)
    if np.any(cluster_ids < 0):
        raise RuntimeError("Some molecules were not assigned to a cluster")
    return center_row_ids, cluster_ids, center_similarities, float(terminal_distance)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--bits", type=int, default=2048)
    parser.add_argument("--similarity-cutoff", type=float, default=0.60)
    parser.add_argument("--outer-candidates", type=int, default=128)
    parser.add_argument("--inner-candidates", type=int, default=64)
    parser.add_argument(
        "--max-rows", type=int, default=None,
        help="Functional smoke tests only; never use for the production audit.",
    )
    args = parser.parse_args()
    if not 0.0 < args.similarity_cutoff < 1.0:
        raise ValueError("--similarity-cutoff must lie strictly between 0 and 1")

    source_csv = args.csv.resolve()
    frame = pd.read_csv(source_csv).reset_index(drop=True)
    if args.max_rows is not None:
        if args.max_rows < 25:
            raise ValueError("--max-rows must be at least 25")
        frame = frame.iloc[:args.max_rows].reset_index(drop=True)
    required = {"inchi", "smiles", *TASKS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset lacks required columns: {sorted(missing)}")
    labels = frame.loc[:, TASKS].to_numpy(dtype=np.int8)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Endpoint masks must be binary")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fingerprints = build_fingerprints(
        frame["smiles"].astype(str).tolist(), args.radius, args.bits
    )
    center_rows, cluster_ids, center_similarities, terminal_distance = (
        maxmin_clusters(fingerprints, args.similarity_cutoff, args.seed)
    )
    grouped: dict[int, list[int]] = defaultdict(list)
    for row_id, cluster_id in enumerate(cluster_ids):
        grouped[int(cluster_id)].append(row_id)
    group_keys = sorted(grouped)
    groups = [grouped[key] for key in group_keys]

    outer_assignment, outer_score = greedy_group_folds(
        groups, labels, n_splits=5, candidates=args.outer_candidates,
        seed=args.seed,
    )
    row_outer_fold = np.full(len(frame), -1, dtype=np.int8)
    for group_index, fold_index in enumerate(outer_assignment):
        row_outer_fold[groups[group_index]] = fold_index
    if np.any(row_outer_fold < 0):
        raise RuntimeError("Some molecules were not assigned to an outer fold")

    nested_folds = []
    count_rows = []
    for outer_fold in range(5):
        outer_ids = np.flatnonzero(row_outer_fold == outer_fold).astype(int).tolist()
        development_group_indices = [
            index for index, assigned in enumerate(outer_assignment)
            if assigned != outer_fold
        ]
        development_groups = [groups[index] for index in development_group_indices]
        inner_assignment, inner_score = greedy_group_folds(
            development_groups, labels, n_splits=5,
            candidates=args.inner_candidates, seed=args.seed + 1000 + outer_fold,
        )
        dev_stats = group_statistics(development_groups, labels)
        dev_target = dev_stats.sum(axis=0) / 5
        bin_scores = []
        for bin_index in range(5):
            selected = np.flatnonzero(inner_assignment == bin_index)
            bin_scores.append(float(np.square(
                (dev_stats[selected].sum(axis=0) - dev_target)
                / np.maximum(dev_target, 1.0)
            ).sum()))
        validation_bin = int(np.argmin(bin_scores))
        inner_val_ids = sorted(
            row_id
            for group_index, row_ids in enumerate(development_groups)
            if inner_assignment[group_index] == validation_bin
            for row_id in row_ids
        )
        inner_train_ids = sorted(
            row_id
            for group_index, row_ids in enumerate(development_groups)
            if inner_assignment[group_index] != validation_bin
            for row_id in row_ids
        )
        partitions = {
            "inner_train": inner_train_ids,
            "inner_val": inner_val_ids,
            "outer_test": sorted(outer_ids),
        }
        sets = {name: set(values) for name, values in partitions.items()}
        if (sets["inner_train"] & sets["inner_val"]
                or sets["inner_train"] & sets["outer_test"]
                or sets["inner_val"] & sets["outer_test"]):
            raise RuntimeError("Nested chemical-cluster partitions overlap")
        if set.union(*sets.values()) != set(range(len(frame))):
            raise RuntimeError("Nested partitions do not cover all molecules")
        cluster_sets = {
            name: {int(cluster_ids[row_id]) for row_id in values}
            for name, values in partitions.items()
        }
        if (cluster_sets["inner_train"] & cluster_sets["inner_val"]
                or cluster_sets["inner_train"] & cluster_sets["outer_test"]
                or cluster_sets["inner_val"] & cluster_sets["outer_test"]):
            raise RuntimeError("A chemical cluster crosses nested partitions")
        fold_payload = {
            "fold": outer_fold,
            "inner_train_row_ids": inner_train_ids,
            "inner_val_row_ids": inner_val_ids,
            "outer_test_row_ids": sorted(outer_ids),
            "inner_train_label_counts": label_counts(inner_train_ids, labels),
            "inner_val_label_counts": label_counts(inner_val_ids, labels),
            "outer_test_label_counts": label_counts(outer_ids, labels),
            "inner_assignment_score": inner_score,
            "inner_validation_bin": validation_bin,
        }
        nested_folds.append(fold_payload)
        for partition, row_ids in partitions.items():
            counts = label_counts(row_ids, labels)
            count_rows.append({
                "fold": outer_fold,
                "partition": partition,
                "molecules": len(row_ids),
                **{DISPLAY[task]: counts[task] for task in DISPLAY_ORDER},
            })

    assignment_frame = frame.loc[:, ["inchi", "smiles"]].copy()
    assignment_frame.insert(0, "row_id", np.arange(len(frame)))
    assignment_frame["chemical_cluster_id"] = cluster_ids
    assignment_frame["cluster_center_row_id"] = [
        center_rows[int(cluster_id)] for cluster_id in cluster_ids
    ]
    assignment_frame["tanimoto_to_cluster_center"] = center_similarities
    assignment_frame["outer_fold"] = row_outer_fold
    assignment_frame.to_csv(
        output / "chemical_cluster_assignments.csv", index=False
    )
    counts_frame = pd.DataFrame(count_rows)
    count_columns = [
        "fold", "partition", "molecules",
        *[DISPLAY[task] for task in DISPLAY_ORDER],
    ]
    counts_frame.loc[:, count_columns].to_csv(
        output / "partition_endpoint_counts.csv", index=False
    )

    endpoint_feasibility = {}
    for task in DISPLAY_ORDER:
        outer = [fold["outer_test_label_counts"][task] for fold in nested_folds]
        inner = [fold["inner_val_label_counts"][task] for fold in nested_folds]
        endpoint_feasibility[DISPLAY[task]] = {
            "outer_test_counts": outer,
            "inner_validation_counts": inner,
            "computable_all_folds": min(outer) > 0 and min(inner) > 0,
            "all_partitions_at_least_10": min(outer) >= 10 and min(inner) >= 10,
            "minimum_outer_test": min(outer),
            "minimum_inner_validation": min(inner),
        }

    group_sizes = sorted((len(values) for values in groups), reverse=True)
    quantiles = np.quantile(
        center_similarities, [0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]
    )
    audit = {
        "schema": "gcri_morgan_maxmin_cluster_feasibility_v1",
        "dataset": str(source_csv),
        "dataset_sha256": sha256(source_csv),
        "smoke_subset_rows": args.max_rows,
        "seed": args.seed,
        "molecules": len(frame),
        "fingerprint": {
            "type": "Morgan",
            "radius": args.radius,
            "bits": args.bits,
            "include_chirality": False,
            "count_simulation": False,
        },
        "requested_similarity_cutoff": args.similarity_cutoff,
        "distance_threshold": 1.0 - args.similarity_cutoff,
        "maxmin_terminal_distance": terminal_distance,
        "chemical_clusters": len(groups),
        "largest_cluster_sizes": group_sizes[:20],
        "center_similarity_quantiles": {
            name: float(value) for name, value in zip(
                ["minimum", "p05", "p25", "median", "p75", "p95", "maximum"],
                quantiles,
            )
        },
        "target_outer_fold_size": len(frame) / 5,
        "outer_assignment_score": outer_score,
        "endpoint_feasibility": endpoint_feasibility,
        "stability_flag_rule": (
            "Counts below 10 are flagged as unstable; zero labels make the "
            "endpoint-fold MAE undefined"
        ),
    }
    split_payload = {
        "schema": "gcri_morgan_maxmin_cluster_nested_k5_v1",
        "dataset": str(source_csv),
        "dataset_sha256": sha256(source_csv),
        "strategy": (
            "Morgan radius-2 2048-bit MaxMin-center nearest-cluster-disjoint "
            "outer and inner partitions"
        ),
        "seed": args.seed,
        "n_splits": 5,
        "similarity_cutoff": args.similarity_cutoff,
        "task_order": list(TASKS),
        "total_rows": len(frame),
        "outer_assignment_score": outer_score,
        "folds": nested_folds,
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    split_name = f"chemical_cluster_nested_k5_seed{args.seed}.json"
    (output / split_name).write_text(json.dumps(split_payload, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

