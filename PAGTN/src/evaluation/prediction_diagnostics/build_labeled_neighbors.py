#!/usr/bin/env python
"""Audit endpoint-labeled inner-training proximity and residuals for nested PAGTN-MTL."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator


TASKS = ("NP-KV", "SP-KV", "MP-KV", "P-KV", "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN")
DISPLAY = ("NP-K", "SNP-K", "MP-K", "P-K", "NP-VDK", "SNP-VDK", "MP-VDK", "P-VDK")
OBSERVATIONS = np.array([11049, 406, 78, 3569, 6294, 32068, 54, 3434])
BIN_EDGES = [-np.inf, 0.2, 0.4, 0.6, 0.8, np.inf]
BIN_NAMES = ["<0.2", "0.2-<0.4", "0.4-<0.6", "0.6-<0.8", "0.8-1.0"]
N_MOLECULES = 45718
_FINGERPRINTS = []


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path, decompress=False):
    digest = hashlib.sha256()
    opener = gzip.open if decompress and path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(predicted, split, report):
    sources = [report, split, predicted]
    hashes = {str(path): sha256(path, decompress=True) for path in sources}
    with (gzip.open if report.suffix == ".gz" else open)(report, "rt", encoding="utf-8") as handle:
        proof = json.load(handle)
    with (gzip.open if split.suffix == ".gz" else open)(split, "rt", encoding="utf-8") as handle:
        fold_spec = json.load(handle)
    require(proof["branch"] == "nested" and proof["status"] == "PASS", "Nested report not verified")
    require(
        hashes[str(split)] == proof["split_sha256"]
        and fold_spec["dataset_sha256"] == proof["dataset_sha256"],
        "Data or split provenance mismatch",
    )
    require(
        hashes[str(predicted)] == proof["artifact_sha256"]["primary_pagtn_all_endpoint_predictions.csv"],
        "Prediction hash mismatch",
    )
    require(fold_spec["n_splits"] == 5 and fold_spec["total_rows"] == N_MOLECULES, "Unexpected split size")

    wide = pd.read_csv(predicted).sort_values("row_id").reset_index(drop=True)
    row_ids = np.arange(N_MOLECULES)
    require(np.array_equal(wide["row_id"], row_ids), "Noncontiguous prediction IDs")
    require(
        not wide["inchi"].isna().any() and not wide["smiles"].isna().any()
        and not wide["inchi"].duplicated().any(),
        "Missing or repeated molecular identity",
    )
    masks = wide[[f"{t}_observed" for t in DISPLAY]].to_numpy()
    require(np.isin(masks, (0, 1)).all(), "Nonbinary training mask")
    labels = masks.astype(bool)
    require(np.array_equal(labels.sum(axis=0), OBSERVATIONS), "Unexpected endpoint counts")
    actual = wide[[f"{t}_experimental" for t in DISPLAY]].to_numpy(float)
    prediction = wide[[f"{t}_predicted" for t in DISPLAY]].to_numpy(float)
    require(np.array_equal(np.isfinite(actual), labels), "Experimental RIs absent or populated incorrectly")
    require(np.isfinite(prediction).all(), "Nonfinite PAGTN prediction")

    outer_fold = np.full(N_MOLECULES, -1, dtype=np.int8)
    visits = np.zeros(N_MOLECULES, dtype=int)
    job_args = []
    for fold in fold_spec["folds"]:
        fold_id = fold["fold"]
        test = np.array(fold["outer_test_row_ids"], dtype=int)
        train = np.array(fold["inner_train_row_ids"], dtype=int)
        validation = np.array(fold["inner_val_row_ids"], dtype=int)
        require(np.array_equal(np.sort(np.r_[train, validation, test]), row_ids), f"Invalid fold partition: {fold_id}")
        for j, task in enumerate(TASKS):
            for ids, subset in ((train, "inner_train"), (validation, "inner_val"), (test, "outer_test")):
                require(
                    labels[ids, j].sum() == fold[f"{subset}_label_counts"][task],
                    f"Label counts differ: {fold_id}/{subset}/{task}",
                )
        outer_fold[test] = fold_id
        visits[test] += 1
        job_args.append((fold_id, test, train, labels[train]))
    require(np.all(visits == 1) and np.unique(outer_fold).tolist() == list(range(5)), "Incomplete outer folds")
    return wide, labels, actual, prediction, outer_fold, job_args, hashes


def initialize_worker(serialized_fingerprints):
    global _FINGERPRINTS
    _FINGERPRINTS = [DataStructs.ExplicitBitVect(bits) for bits in serialized_fingerprints]


def search_fold(args):
    fold, test_ids, train_ids, train_labels = args
    fp = _FINGERPRINTS
    train_fps = [fp[i] for i in train_ids]
    shared_scores = np.empty(len(test_ids))
    shared_ids = np.empty(len(test_ids), dtype=int)
    scores = np.empty((len(test_ids), len(TASKS)))
    nearest = np.empty(scores.shape, dtype=int)
    pools = [np.flatnonzero(train_labels[:, j]) for j in range(len(TASKS))]
    counts = np.array([len(pool) for pool in pools])
    require(np.all(counts > 0), f"No endpoint references in fold {fold}")
    for q, row_id in enumerate(test_ids):
        similarities = np.asarray(DataStructs.BulkTanimotoSimilarity(fp[row_id], train_fps))
        shared_idx = int(np.argmax(similarities))
        shared_scores[q], shared_ids[q] = similarities[shared_idx], train_ids[shared_idx]
        for j, pool in enumerate(pools):
            # Restrict the exact full-pool score vector to same-endpoint labels.
            idx = shared_idx if train_labels[shared_idx, j] else pool[np.argmax(similarities[pool])]
            scores[q, j], nearest[q, j] = similarities[idx], train_ids[idx]
    for j, task in enumerate(TASKS):
        require(np.isin(nearest[:, j], train_ids[pools[j]]).all(), f"Invalid labeled reference: {fold}/{task}")
    require(np.all(scores <= shared_scores[:, None] + 1e-12), f"Labeled score exceeds shared maximum in fold {fold}")
    print(f"fold {fold}: {len(test_ids)} queries, {len(train_ids)} inner-training references", flush=True)
    return test_ids, shared_scores, shared_ids, scores, nearest, counts


def summarize(frame):
    for (endpoint, observed), group in frame.groupby(["endpoint_id", "observed"], sort=False):
        values = group["nearest_labeled_similarity"]
        yield {
            "endpoint_id": endpoint, "observed": observed, "n": len(group),
            "sparse_endpoint": group["sparse_endpoint"].iloc[0],
            "inner_train_labeled_n_min": group["inner_train_labeled_n"].min(),
            "inner_train_labeled_n_max": group["inner_train_labeled_n"].max(),
            "shared_median": group["nearest_shared_similarity"].median(),
            "labeled_p05": values.quantile(0.05), "labeled_p25": values.quantile(0.25),
            "labeled_median": values.median(), "labeled_p75": values.quantile(0.75),
            "labeled_p95": values.quantile(0.95), "labeled_fraction_ge_0_8": values.ge(0.8).mean(),
            "median_similarity_gap": group["similarity_gap"].median(),
        }


def summarize_residuals(frame, binning):
    observed = frame.loc[frame["observed"]].copy()
    group_by = ["endpoint_id"]
    if binning:
        observed["labeled_similarity_bin"] = pd.cut(
            observed["nearest_labeled_similarity"], BIN_EDGES, labels=BIN_NAMES, right=False,
        )
        group_by.append("labeled_similarity_bin")
    summary = (
        observed.groupby(group_by, sort=False, observed=False)
        .agg(
            n=("absolute_error", "size"), mae=("absolute_error", "mean"),
            median_absolute_error=("absolute_error", "median"),
            p90_absolute_error=("absolute_error", lambda s: s.quantile(0.90)),
            p95_absolute_error=("absolute_error", lambda s: s.quantile(0.95)),
            mean_signed_error=("signed_error", "mean"), median_signed_error=("signed_error", "median"),
            p05_signed_error=("signed_error", lambda s: s.quantile(0.05)),
            p95_signed_error=("signed_error", lambda s: s.quantile(0.95)),
        )
        .reset_index()
    )
    summary["sparse_endpoint"] = summary["endpoint_id"].isin(("MP-K", "MP-VDK"))
    if binning:
        summary["sparse_bin_n_lt_10"] = summary["n"] < 10
        order = pd.MultiIndex.from_product([DISPLAY, BIN_NAMES])
        summary = summary.set_index(group_by).reindex(order).rename_axis(group_by).reset_index()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True, type=Path, help="Verified all-endpoint wide predictions, CSV or CSV.GZ")
    parser.add_argument("--splits", required=True, type=Path, help="Exact nested split, JSON or JSON.GZ")
    parser.add_argument("--proof", required=True, type=Path, help="Nested REPORT_COMPLETE.json")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    require(1 <= args.workers <= 5, "Use one to five fold workers")

    data, labels, actual, prediction, folds, jobs, hashes = load_inputs(
        args.predictions, args.splits, args.proof,
    )
    print("Verified 45,718 molecules, five exact inner-training assignments and all nested PAGTN-MTL predictions", flush=True)
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False, countSimulation=False,
    )
    fingerprints = []
    for row_id, smiles in enumerate(data["smiles"]):
        molecule = Chem.MolFromSmiles(smiles)
        require(molecule is not None, f"Invalid SMILES at row {row_id}")
        fingerprints.append(generator.GetFingerprint(molecule).ToBinary())
    print("Built 45,718 exact binary Morgan fingerprints", flush=True)

    shape = labels.shape
    shared = np.full(N_MOLECULES, np.nan)
    shared_ids = np.full(N_MOLECULES, -1, dtype=int)
    labeled = np.full(shape, np.nan)
    nearest = np.full(shape, -1, dtype=int)
    labeled_n = np.zeros(shape, dtype=int)
    if args.workers == 1:
        initialize_worker(fingerprints)
        results = map(search_fold, jobs)
        for ids, parent, shared_neighbors, scores, neighbors, counts in results:
            shared[ids], shared_ids[ids] = parent, shared_neighbors
            labeled[ids], nearest[ids], labeled_n[ids] = scores, neighbors, counts
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, initializer=initialize_worker, initargs=(fingerprints,),
        ) as pool:
            for ids, parent, shared_neighbors, scores, neighbors, counts in pool.map(search_fold, jobs):
                shared[ids], shared_ids[ids] = parent, shared_neighbors
                labeled[ids], nearest[ids], labeled_n[ids] = scores, neighbors, counts
    require(
        np.isfinite(shared).all() and np.isfinite(labeled).all()
        and np.all(nearest >= 0) and np.all(shared_ids >= 0) and np.all(labeled_n > 0),
        "Incomplete similarity results",
    )

    frame = pd.concat([
        pd.DataFrame({
            "row_id": np.arange(N_MOLECULES), "outer_fold": folds, "endpoint_id": endpoint,
            "observed": labels[:, j], "experimental_ri": actual[:, j], "predicted_ri": prediction[:, j],
            "signed_error": prediction[:, j] - actual[:, j],
            "absolute_error": np.abs(prediction[:, j] - actual[:, j]),
            "nearest_shared_training_row_id": shared_ids, "nearest_shared_similarity": shared,
            "nearest_labeled_training_row_id": nearest[:, j], "nearest_labeled_similarity": labeled[:, j],
            "similarity_gap": np.maximum(shared - labeled[:, j], 0), "inner_train_labeled_n": labeled_n[:, j],
            "sparse_endpoint": OBSERVATIONS[j] < 100,
        }) for j, endpoint in enumerate(DISPLAY)
    ], ignore_index=True)
    require(len(frame) == 365744 and frame["observed"].sum() == 56952, "Incorrect output coverage")
    require(not frame.duplicated(["row_id", "endpoint_id"]).any(), "Repeated output IDs")

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    pairs = out / "labeled_neighbor_predictions.csv.gz"
    frame.to_csv(pairs, index=False, compression={"method": "gzip", "mtime": 0})
    summary = pd.DataFrame(summarize(frame))
    endpoint_residuals = summarize_residuals(frame, False)
    bin_residuals = summarize_residuals(frame, True)
    require(int(endpoint_residuals["n"].sum()) == int(bin_residuals["n"].sum()) == 56952, "Residual bins lost observations")
    require(len(bin_residuals) == 40, "Expected five bins per endpoint")
    outputs = [pairs]
    for filename, table in (
        ("endpoint_labeled_proximity_summary.csv", summary),
        ("endpoint_residual_summary.csv", endpoint_residuals),
        ("labeled_similarity_bin_residual_summary.csv", bin_residuals),
    ):
        path = out / filename
        table.to_csv(path, index=False)
        outputs.append(path)

    receipt = {
        "status": "PASS", "method": "Exact maximum over same-endpoint labels in the outer fold's inner-training split",
        "fingerprint": {"radius": 2, "bits": 2048, "include_chirality": False, "count_simulation": False},
        "rdkit_version": rdBase.rdkitVersion,
        "shared_validation": "Every query compared with every inner-training molecule; exact scores restricted to labeled pools",
        "input_hash_scope": "Content bytes after any gzip decompression",
        "signed_residual": "prediction minus observed RI, measured targets only",
        "observed_pairs": 56952, "unmeasured_pairs": 308792, "molecule_endpoint_pairs": 365744,
        "sparse_endpoint_definition": "fewer than 100 observed labels across all outer folds",
        "sparse_bin_definition": "fewer than 10 observed labels; descriptive only",
        "input_sha256": hashes, "output_sha256": {p.name: sha256(p) for p in outputs},
    }
    (out / "labeled_neighbor_audit.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(summary.round(3).to_string(index=False), flush=True)
    print(endpoint_residuals.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
