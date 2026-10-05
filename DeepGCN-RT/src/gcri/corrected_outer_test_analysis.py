#!/usr/bin/env python
"""Paired molecule-bootstrap analysis for corrected outer-test CV predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


TASK_ORDER = [
    "NP-KV", "SP-KV", "MP-KV", "P-KV",
    "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN",
]
TRUTH_ATOL = 5e-4


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_predictions(path: Path, combined_csv: Path | None, model: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.rename(columns={
        "InChI": "inchi", "prediction": "y_pred", "ri": "y_true",
    })
    if "mask" in frame:
        frame = frame.loc[pd.to_numeric(frame["mask"], errors="raise").eq(1)].copy()
    if "inchi" not in frame:
        if combined_csv is None or "row_id" not in frame:
            raise KeyError(f"{model}: no InChI column and no combined-CSV row-ID mapping")
        combined = pd.read_csv(combined_csv, usecols=["inchi"])
        row_ids = pd.to_numeric(frame["row_id"], errors="raise").astype(int)
        if row_ids.min() < 0 or row_ids.max() >= len(combined):
            raise ValueError(f"{model}: combined-dataset row ID is out of range")
        frame["inchi"] = combined.iloc[row_ids.to_numpy()]["inchi"].to_numpy()
    required = {"task", "fold", "inchi", "y_true", "y_pred"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"{model}: missing prediction columns {missing}")
    result = frame[list(required)].copy()
    result["task"] = result["task"].astype(str)
    result["fold"] = pd.to_numeric(result["fold"], errors="raise").astype(int)
    result["y_true"] = pd.to_numeric(result["y_true"], errors="raise").astype(float)
    result["y_pred"] = pd.to_numeric(result["y_pred"], errors="raise").astype(float)
    if result[list(required)].isna().any().any():
        raise ValueError(f"{model}: missing required prediction values")
    if not set(result["task"]).issubset(TASK_ORDER):
        raise ValueError(f"{model}: unexpected endpoint labels")
    if result.duplicated(["task", "inchi"]).any():
        raise ValueError(f"{model}: duplicate endpoint/InChI predictions")
    return result


def regression_metrics(truth, prediction) -> dict:
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    residual = prediction - truth
    total = np.sum((truth - truth.mean()) ** 2)
    return {
        "n": int(len(truth)),
        "mae": float(np.mean(np.abs(residual))),
        "median_ae": float(np.median(np.abs(residual))),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "bias_pred_minus_true": float(np.mean(residual)),
        "r2": float(1.0 - np.sum(residual**2) / total) if total > 0 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--stl-model-name", required=True)
    parser.add_argument("--mtl-model-name", required=True)
    parser.add_argument("--stl-predictions", type=Path, required=True)
    parser.add_argument("--mtl-predictions", type=Path, required=True)
    parser.add_argument("--combined-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=72)
    args = parser.parse_args()
    if args.bootstrap_replicates < 1000:
        raise ValueError("At least 1,000 bootstrap replicates are required")
    for path in (args.stl_predictions, args.mtl_predictions):
        if not path.is_file():
            raise FileNotFoundError(path)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stl = normalize_predictions(args.stl_predictions, args.combined_csv, args.stl_model_name)
    mtl = normalize_predictions(args.mtl_predictions, args.combined_csv, args.mtl_model_name)
    stl_keys = set(map(tuple, stl[["task", "inchi"]].to_numpy()))
    mtl_keys = set(map(tuple, mtl[["task", "inchi"]].to_numpy()))
    if stl_keys != mtl_keys:
        raise ValueError(
            f"Prediction keys differ: STL-only={len(stl_keys-mtl_keys)}, "
            f"MTL-only={len(mtl_keys-stl_keys)}"
        )

    matched = (
        stl.rename(columns={"fold": "stl_fold", "y_true": "stl_y_true", "y_pred": "stl_y_pred"})
        .merge(
            mtl.rename(columns={"fold": "mtl_fold", "y_true": "mtl_y_true", "y_pred": "mtl_y_pred"}),
            on=["task", "inchi"], how="inner", validate="one_to_one",
        )
    )
    if not np.array_equal(matched["stl_fold"], matched["mtl_fold"]):
        raise ValueError("STL and MTL outer-fold assignments differ")
    truth_abs_difference = np.abs(
        matched["stl_y_true"].to_numpy() - matched["mtl_y_true"].to_numpy()
    )
    max_truth_abs_difference = float(truth_abs_difference.max())
    if max_truth_abs_difference > TRUTH_ATOL:
        raise ValueError(
            "STL and MTL measured RI values differ beyond the declared "
            f"float32 tolerance: maximum={max_truth_abs_difference}, "
            f"tolerance={TRUTH_ATOL}"
        )
    matched["fold"] = matched["stl_fold"].astype(int)
    matched["y_true"] = matched["stl_y_true"].astype(float)
    matched["stl_absolute_error"] = (matched["stl_y_pred"] - matched["y_true"]).abs()
    matched["mtl_absolute_error"] = (matched["mtl_y_pred"] - matched["y_true"]).abs()
    matched["delta_absolute_error"] = matched["stl_absolute_error"] - matched["mtl_absolute_error"]
    folds_per_molecule = matched.groupby("inchi")["fold"].nunique()
    if not folds_per_molecule.eq(1).all():
        raise ValueError("A molecule occurs in more than one outer fold")
    counts = matched.groupby("task", observed=True).size().to_dict()
    if set(counts) != set(TASK_ORDER) or any(counts[task] <= 0 for task in TASK_ORDER):
        raise ValueError(f"Incomplete endpoint coverage: {counts}")
    matched["task"] = pd.Categorical(matched["task"], TASK_ORDER, ordered=True)
    matched = matched.sort_values(["task", "fold", "inchi"], kind="stable").reset_index(drop=True)
    matched.to_csv(args.output_dir / "matched_outer_test_predictions.csv", index=False)

    pooled_rows, fold_rows = [], []
    for task in TASK_ORDER:
        subset = matched.loc[matched["task"].eq(task)]
        for model, column in ((args.stl_model_name, "stl_y_pred"), (args.mtl_model_name, "mtl_y_pred")):
            pooled_rows.append({"scope": "endpoint", "task": task, "model": model,
                                **regression_metrics(subset["y_true"], subset[column])})
            for fold in range(5):
                fold_subset = subset.loc[subset["fold"].eq(fold)]
                if fold_subset.empty:
                    raise ValueError(f"{task}: outer fold {fold} has no predictions")
                fold_rows.append({"task": task, "fold": fold, "model": model,
                                  **regression_metrics(fold_subset["y_true"], fold_subset[column])})
    pooled = pd.DataFrame(pooled_rows)
    fold_metrics = pd.DataFrame(fold_rows)
    summary_rows = []
    for model, column in ((args.stl_model_name, "stl_y_pred"), (args.mtl_model_name, "mtl_y_pred")):
        endpoint = pooled.loc[pooled["model"].eq(model)]
        summary_rows.extend([
            {"scope": "macro", "task": "MACRO", "model": model,
             "n": int(endpoint["n"].sum()), "mae": float(endpoint["mae"].mean())},
            {"scope": "micro", "task": "MICRO", "model": model,
             **regression_metrics(matched["y_true"], matched[column])},
        ])
    pooled = pd.concat([pooled, pd.DataFrame(summary_rows)], ignore_index=True)
    pooled.to_csv(args.output_dir / "pooled_metrics.csv", index=False)
    fold_metrics.to_csv(args.output_dir / "fold_metrics.csv", index=False)

    comparison_rows = []
    for task in TASK_ORDER + ["MACRO", "MICRO"]:
        stl_mae = float(pooled.loc[(pooled["task"] == task) & (pooled["model"] == args.stl_model_name), "mae"].iloc[0])
        mtl_mae = float(pooled.loc[(pooled["task"] == task) & (pooled["model"] == args.mtl_model_name), "mae"].iloc[0])
        comparison_rows.append({
            "task": task, "n": int(counts[task]) if task in counts else (int(len(matched)) if task == "MICRO" else None),
            "stl_mae": stl_mae, "mtl_mae": mtl_mae,
            "delta_mae_stl_minus_mtl": stl_mae - mtl_mae,
            "improvement_percent": 100.0 * (stl_mae - mtl_mae) / stl_mae,
        })
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(args.output_dir / "pooled_comparison.csv", index=False)

    molecules = pd.Index(sorted(matched["inchi"].unique()), name="inchi")
    molecule_index = pd.Series(np.arange(len(molecules)), index=molecules)
    task_index = {task: index for index, task in enumerate(TASK_ORDER)}
    mask = np.zeros((len(molecules), len(TASK_ORDER)), dtype=np.float64)
    stl_ae = np.zeros_like(mask)
    mtl_ae = np.zeros_like(mask)
    for row in matched.itertuples(index=False):
        i = int(molecule_index.loc[row.inchi])
        j = task_index[str(row.task)]
        mask[i, j] = 1.0
        stl_ae[i, j] = row.stl_absolute_error
        mtl_ae[i, j] = row.mtl_absolute_error

    rng = np.random.default_rng(args.bootstrap_seed)
    probabilities = np.full(len(molecules), 1.0 / len(molecules))
    columns = [f"delta_mae_{task}" for task in TASK_ORDER] + ["delta_mae_MACRO", "delta_mae_MICRO"]
    bootstrap = np.empty((args.bootstrap_replicates, len(columns)), dtype=np.float64)
    chunk = 20
    for start in range(0, args.bootstrap_replicates, chunk):
        size = min(chunk, args.bootstrap_replicates - start)
        weights = rng.multinomial(len(molecules), probabilities, size=size).astype(np.float64)
        task_counts = weights @ mask
        if np.any(task_counts == 0):
            raise RuntimeError("A bootstrap sample contains an endpoint with zero observations")
        stl_task = (weights @ stl_ae) / task_counts
        mtl_task = (weights @ mtl_ae) / task_counts
        delta = stl_task - mtl_task
        total_counts = task_counts.sum(axis=1)
        micro_stl = (weights @ stl_ae.sum(axis=1)) / total_counts
        micro_mtl = (weights @ mtl_ae.sum(axis=1)) / total_counts
        bootstrap[start:start + size, :len(TASK_ORDER)] = delta
        bootstrap[start:start + size, len(TASK_ORDER)] = delta.mean(axis=1)
        bootstrap[start:start + size, len(TASK_ORDER) + 1] = micro_stl - micro_mtl
    bootstrap_frame = pd.DataFrame(bootstrap, columns=columns)
    bootstrap_frame.insert(0, "replicate", np.arange(args.bootstrap_replicates))
    bootstrap_frame.to_csv(args.output_dir / "molecule_bootstrap_10000.csv", index=False)
    point = comparison.set_index("task")["delta_mae_stl_minus_mtl"]
    ci_rows = []
    for task in TASK_ORDER + ["MACRO", "MICRO"]:
        values = bootstrap_frame[f"delta_mae_{task}"].to_numpy()
        ci_rows.append({
            "task": task, "delta_mae": float(point.loc[task]),
            "ci95_lower": float(np.quantile(values, 0.025)),
            "ci95_upper": float(np.quantile(values, 0.975)),
            "bootstrap_replicates": args.bootstrap_replicates,
            "bootstrap_seed": args.bootstrap_seed,
        })
    intervals = pd.DataFrame(ci_rows)
    intervals.to_csv(args.output_dir / "deltaMAE_bootstrap_CI.csv", index=False)

    audit = {
        "status": "PASS", "analysis": "corrected_outer_test_cv_paired_molecule_bootstrap",
        "backbone": args.backbone, "stl_model": args.stl_model_name,
        "mtl_model": args.mtl_model_name,
        "inputs": {"stl": str(args.stl_predictions), "stl_sha256": sha256(args.stl_predictions),
                   "mtl": str(args.mtl_predictions), "mtl_sha256": sha256(args.mtl_predictions)},
        "matched_observations": int(len(matched)), "unique_molecules": int(len(molecules)),
        "truth_comparison": {
            "maximum_absolute_difference_ri_units": max_truth_abs_difference,
            "absolute_tolerance_ri_units": TRUTH_ATOL,
            "relative_tolerance": 0.0,
            "interpretation": "CSV-decimal versus float32 tensor representation",
        },
        "endpoint_counts": {task: int(counts[task]) for task in TASK_ORDER},
        "outer_fold_count": int(matched["fold"].nunique()),
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_seed": args.bootstrap_seed,
        "delta_definition": "MAE_STL_minus_MAE_MTL; positive favors MTL",
        "output_sha256": {
            "matched": sha256(args.output_dir / "matched_outer_test_predictions.csv"),
            "intervals": sha256(args.output_dir / "deltaMAE_bootstrap_CI.csv"),
        },
    }
    (args.output_dir / "analysis_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    print(comparison.to_string(index=False))
    print(intervals.to_string(index=False))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
