#!/usr/bin/env python
"""Create and audit strict Bemis--Murcko scaffold-disjoint nested folds."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


TASKS = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)
DISPLAY = {
    "SP-KV": "SNP-KV",
    "NP-KV": "NP-KV",
    "P-KV": "P-KV",
    "SP-VAN": "SNP-VAN",
    "NP-VAN": "NP-VAN",
    "P-VAN": "P-VAN",
    "MP-KV": "MP-KV",
    "MP-VAN": "MP-VAN",
}
DISPLAY_ORDER = (
    "NP-KV", "SP-KV", "MP-KV", "P-KV",
    "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scaffold(smiles: str) -> str:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return MurckoScaffold.MurckoScaffoldSmiles(
        mol=molecule, includeChirality=False
    )


def group_statistics(groups: list[list[int]], labels: np.ndarray) -> np.ndarray:
    statistics = np.zeros((len(groups), 1 + labels.shape[1]), dtype=np.float64)
    for index, row_ids in enumerate(groups):
        statistics[index, 0] = len(row_ids)
        statistics[index, 1:] = labels[row_ids].sum(axis=0)
    return statistics


def assignment_score(counts: np.ndarray, target: np.ndarray) -> float:
    scale = np.maximum(target, 1.0)
    return float(np.square((counts - target) / scale).sum())


def greedy_group_folds(
    groups: list[list[int]], labels: np.ndarray, n_splits: int,
    candidates: int, seed: int,
) -> tuple[np.ndarray, float]:
    stats = group_statistics(groups, labels)
    target = stats.sum(axis=0) / n_splits
    base_priority = np.max(stats / np.maximum(target, 1.0), axis=1)
    rng = np.random.default_rng(seed)
    best_assignment = None
    best_score = float("inf")
    for candidate in range(candidates):
        jitter = rng.uniform(0.0, 1e-9, size=len(groups))
        order = np.lexsort((jitter, -stats[:, 0], -base_priority))
        fold_counts = np.zeros((n_splits, stats.shape[1]), dtype=np.float64)
        fold_groups = np.zeros(n_splits, dtype=np.int64)
        assignment = np.full(len(groups), -1, dtype=np.int16)
        for group_index in order:
            scores = []
            for fold_index in range(n_splits):
                proposed = fold_counts.copy()
                proposed[fold_index] += stats[group_index]
                score = assignment_score(proposed, target)
                # A very small group-count term makes ties deterministic without
                # overriding molecule/endpoint balance.
                score += 1e-10 * float((fold_groups[fold_index] + 1) ** 2)
                scores.append(score)
            minimum = min(scores)
            choices = np.flatnonzero(np.isclose(scores, minimum, rtol=0, atol=1e-12))
            selected = int(rng.choice(choices))
            assignment[group_index] = selected
            fold_counts[selected] += stats[group_index]
            fold_groups[selected] += 1
        score = assignment_score(fold_counts, target)
        if score < best_score:
            best_score = score
            best_assignment = assignment.copy()
    if best_assignment is None or np.any(best_assignment < 0):
        raise RuntimeError("No complete scaffold assignment was generated")
    return best_assignment, best_score


def label_counts(row_ids: list[int], labels: np.ndarray) -> dict[str, int]:
    values = labels[row_ids].sum(axis=0).astype(int)
    return {task: int(value) for task, value in zip(TASKS, values)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--outer-candidates", type=int, default=128)
    parser.add_argument("--inner-candidates", type=int, default=64)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)

    frame = pd.read_csv(args.csv.resolve()).reset_index(drop=True)
    required = {"inchi", "smiles", *TASKS}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Dataset lacks required columns: {sorted(missing)}")
    labels = frame.loc[:, TASKS].to_numpy(dtype=np.int8)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Endpoint masks must be binary")

    scaffolds = []
    for index, value in enumerate(frame["smiles"].astype(str)):
        scaffolds.append(scaffold(value))
        if (index + 1) % 5000 == 0:
            print(f"Scaffolds: {index + 1}/{len(frame)}", flush=True)
    grouped: dict[str, list[int]] = defaultdict(list)
    for row_id, value in enumerate(scaffolds):
        grouped[value].append(row_id)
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
        # Choose the most representative one-fifth as inner validation.
        dev_stats = group_statistics(development_groups, labels)
        dev_target = dev_stats.sum(axis=0) / 5
        bin_scores = []
        for bin_index in range(5):
            selected = np.flatnonzero(inner_assignment == bin_index)
            bin_scores.append(
                float(np.square((dev_stats[selected].sum(axis=0) - dev_target)
                                / np.maximum(dev_target, 1.0)).sum())
            )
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
        if sets["inner_train"] & sets["inner_val"] or sets["inner_train"] & sets["outer_test"] or sets["inner_val"] & sets["outer_test"]:
            raise RuntimeError("Nested scaffold partitions overlap")
        if set.union(*sets.values()) != set(range(len(frame))):
            raise RuntimeError("Nested scaffold partitions do not cover all molecules")
        scaffold_sets = {
            name: {scaffolds[row_id] for row_id in values}
            for name, values in partitions.items()
        }
        if scaffold_sets["inner_train"] & scaffold_sets["inner_val"] or scaffold_sets["inner_train"] & scaffold_sets["outer_test"] or scaffold_sets["inner_val"] & scaffold_sets["outer_test"]:
            raise RuntimeError("A scaffold crosses nested partitions")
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
    assignment_frame["murcko_scaffold"] = scaffolds
    assignment_frame["empty_scaffold"] = assignment_frame["murcko_scaffold"].eq("")
    assignment_frame["outer_fold"] = row_outer_fold
    assignment_frame.to_csv(output / "scaffold_assignments.csv", index=False)
    counts_frame = pd.DataFrame(count_rows)
    count_columns = ["fold", "partition", "molecules", *[DISPLAY[t] for t in DISPLAY_ORDER]]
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
    empty_size = len(grouped.get("", []))
    audit = {
        "schema": "gcri_strict_murcko_scaffold_feasibility_v1",
        "dataset": str(args.csv.resolve()),
        "dataset_sha256": sha256(args.csv.resolve()),
        "seed": args.seed,
        "molecules": len(frame),
        "scaffold_groups": len(groups),
        "empty_scaffold_molecules": empty_size,
        "empty_scaffold_fraction": empty_size / len(frame),
        "largest_group_sizes": group_sizes[:20],
        "target_outer_fold_size": len(frame) / 5,
        "outer_assignment_score": outer_score,
        "endpoint_feasibility": endpoint_feasibility,
        "strict_scaffold_definition": (
            "RDKit Bemis-Murcko scaffold without chirality; all molecules with "
            "an empty scaffold are one shared strict-scaffold group"
        ),
        "stability_flag_rule": (
            "Counts below 10 are flagged as unstable; zero labels make the "
            "endpoint-fold MAE undefined"
        ),
    }
    split_payload = {
        "schema": "gcri_strict_murcko_nested_k5_feasibility_v1",
        "dataset": str(args.csv.resolve()),
        "dataset_sha256": sha256(args.csv.resolve()),
        "strategy": "strict Bemis-Murcko scaffold-disjoint outer and inner partitions",
        "seed": args.seed,
        "n_splits": 5,
        "task_order": list(TASKS),
        "total_rows": len(frame),
        "outer_assignment_score": outer_score,
        "folds": nested_folds,
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    (output / f"strict_scaffold_nested_k5_seed{args.seed}.json").write_text(
        json.dumps(split_payload, indent=2) + "\n"
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()

