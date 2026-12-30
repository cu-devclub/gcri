#!/usr/bin/env python
"""Aggregate fixed-capacity primary and Morgan-cluster OOF predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from protocol import (
    DISPLAY_NAME, DISPLAY_TASK_ORDER, FINAL_SEEDS, INTERNAL_TASK_ORDER,
    PROTOCOL_TAG, SPLIT_SCHEMES,
)


def sample_sd(values: pd.Series) -> float:
    return float(values.std(ddof=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=72)
    args = parser.parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("--bootstrap-samples must be positive")
    root, output = args.run_root.resolve(), args.output_dir.resolve()
    prediction_files = sorted(root.glob("*/*/*/*/fold_*/seed_*/outer_test_predictions.csv"))
    metric_files = sorted(root.glob("*/*/*/*/fold_*/seed_*/metrics.json"))
    if len(prediction_files) != 180 or len(metric_files) != 180:
        raise RuntimeError(
            f"Expected 180 prediction and metric files; found {len(prediction_files)} and {len(metric_files)}"
        )
    frames = [pd.read_csv(path) for path in prediction_files]
    predictions = pd.concat(frames, ignore_index=True)
    required = {
        "protocol", "backbone", "scheme", "mode", "task", "fold", "seed",
        "inchi", "y_true", "y_pred",
    }
    missing = required - set(predictions.columns)
    if missing or predictions[list(required)].isna().any().any():
        raise RuntimeError(f"Prediction files lack complete required fields: {sorted(missing)}")
    if set(predictions["protocol"]) != {PROTOCOL_TAG}:
        raise RuntimeError("Mixed protocol outputs")
    if set(predictions["scheme"]) != set(SPLIT_SCHEMES):
        raise RuntimeError("Both split schemes are required")
    if set(predictions["backbone"]) != {"pagtn", "deepgcn"}:
        raise RuntimeError("Both backbones are required")
    if set(predictions["seed"].astype(int)) != set(FINAL_SEEDS):
        raise RuntimeError("Seed set differs from the protocol")
    if set(predictions["task"]) != set(INTERNAL_TASK_ORDER):
        raise RuntimeError("Endpoint set differs from established tensor order")

    keys = ["scheme", "backbone", "mode", "task", "fold", "inchi"]
    seed_counts = predictions.groupby(keys, sort=False)["seed"].nunique()
    if not (seed_counts == len(FINAL_SEEDS)).all():
        raise RuntimeError("Not every compound--endpoint prediction has the required seed set")
    truth_spread = predictions.groupby(keys, sort=False)["y_true"].agg(lambda values: float(values.max() - values.min()))
    if float(truth_spread.max()) > 1e-6:
        raise RuntimeError("Ground truth differs across seeds")
    averaged = predictions.groupby(keys, as_index=False, sort=False).agg(
        y_true=("y_true", "first"), y_pred=("y_pred", "mean")
    )
    averaged["absolute_error"] = (averaged["y_true"] - averaged["y_pred"]).abs()
    averaged["display_task"] = averaged["task"].map(DISPLAY_NAME)
    output.mkdir(parents=True, exist_ok=True)
    averaged.to_csv(output / "seed_averaged_oof_predictions.csv", index=False)

    endpoint_fold = averaged.groupby(
        ["scheme", "backbone", "mode", "task", "display_task", "fold"], as_index=False
    ).agg(n=("absolute_error", "size"), mae=("absolute_error", "mean"))
    endpoint_fold.to_csv(output / "endpoint_fold_metrics.csv", index=False)
    endpoint_summary = endpoint_fold.groupby(
        ["scheme", "backbone", "mode", "task", "display_task"], as_index=False
    ).agg(fold_mean_mae=("mae", "mean"), fold_sd_mae=("mae", sample_sd), folds=("fold", "nunique"))
    if not (endpoint_summary["folds"] == 5).all():
        raise RuntimeError("Every endpoint summary must contain five outer folds")
    endpoint_summary.to_csv(output / "endpoint_summary.csv", index=False)

    macro = endpoint_fold.groupby(["scheme", "backbone", "mode", "fold"], as_index=False).agg(
        macro_mae=("mae", "mean"), endpoints=("task", "nunique")
    )
    if not (macro["endpoints"] == 8).all():
        raise RuntimeError("Eight-endpoint macro-MAE is incomplete")
    six = endpoint_fold.loc[~endpoint_fold["task"].isin({"MP-KV", "MP-VAN"})].groupby(
        ["scheme", "backbone", "mode", "fold"], as_index=False
    ).agg(six_endpoint_macro_mae=("mae", "mean"), endpoints=("task", "nunique"))
    if not (six["endpoints"] == 6).all():
        raise RuntimeError("Six-endpoint macro-MAE is incomplete")
    fold_summaries = macro.merge(six, on=["scheme", "backbone", "mode", "fold"], suffixes=("", "_six"))
    fold_summaries.to_csv(output / "macro_fold_metrics.csv", index=False)
    macro_summary = fold_summaries.groupby(["scheme", "backbone", "mode"], as_index=False).agg(
        macro_mean=("macro_mae", "mean"), macro_sd=("macro_mae", sample_sd),
        six_macro_mean=("six_endpoint_macro_mae", "mean"), six_macro_sd=("six_endpoint_macro_mae", sample_sd),
    )
    micro = averaged.groupby(["scheme", "backbone", "mode"], as_index=False).agg(
        micro_mae=("absolute_error", "mean"), observations=("absolute_error", "size")
    )
    overall = macro_summary.merge(micro, on=["scheme", "backbone", "mode"])
    overall.to_csv(output / "overall_summary.csv", index=False)

    stl = averaged.loc[averaged["mode"] == "stl"].rename(columns={"y_pred": "stl_pred", "absolute_error": "stl_error"})
    mtl = averaged.loc[averaged["mode"] == "mtl"].rename(columns={"y_pred": "mtl_pred", "absolute_error": "mtl_error"})
    pair_keys = ["scheme", "backbone", "task", "fold", "inchi"]
    paired = stl[pair_keys + ["y_true", "stl_pred", "stl_error"]].merge(
        mtl[pair_keys + ["y_true", "mtl_pred", "mtl_error"]],
        on=pair_keys, how="inner", validate="one_to_one", suffixes=("_stl", "_mtl"),
    )
    if len(paired) != len(stl) or len(paired) != len(mtl):
        raise RuntimeError("STL and MTL seed-averaged predictions are not exactly paired")
    if float((paired["y_true_stl"] - paired["y_true_mtl"]).abs().max()) > 1e-6:
        raise RuntimeError("Paired STL and MTL ground truths differ")
    paired["delta_mae_contribution"] = paired["stl_error"] - paired["mtl_error"]
    paired.to_csv(output / "paired_seed_averaged_predictions.csv", index=False)

    rng = np.random.default_rng(args.bootstrap_seed)
    comparison_rows = []
    for (scheme, backbone, task), group in paired.groupby(["scheme", "backbone", "task"], sort=False):
        contributions = group["delta_mae_contribution"].to_numpy(dtype=float)
        n = len(contributions)
        estimates = np.empty(args.bootstrap_samples, dtype=float)
        for start in range(0, args.bootstrap_samples, 500):
            size = min(500, args.bootstrap_samples - start)
            indices = rng.integers(0, n, size=(size, n))
            estimates[start:start + size] = contributions[indices].mean(axis=1)
        stl_mae, mtl_mae = float(group["stl_error"].mean()), float(group["mtl_error"].mean())
        comparison_rows.append({
            "scheme": scheme, "backbone": backbone, "task": task,
            "display_task": DISPLAY_NAME[task], "n": n,
            "pooled_stl_mae": stl_mae, "pooled_mtl_mae": mtl_mae,
            "delta_mae_stl_minus_mtl": stl_mae - mtl_mae,
            "mtl_gain_percent": 100.0 * (stl_mae - mtl_mae) / stl_mae,
            "bootstrap_ci_low": float(np.quantile(estimates, 0.025)),
            "bootstrap_ci_high": float(np.quantile(estimates, 0.975)),
            "bootstrap_samples": args.bootstrap_samples,
        })
    comparison = pd.DataFrame(comparison_rows)
    display_rank = {task: index for index, task in enumerate(DISPLAY_TASK_ORDER)}
    comparison["display_rank"] = comparison["display_task"].map(display_rank)
    comparison = comparison.sort_values(["scheme", "backbone", "display_rank"]).drop(columns="display_rank")
    comparison.to_csv(output / "stl_mtl_endpoint_comparison.csv", index=False)

    cost_rows = []
    for path in metric_files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("protocol") != PROTOCOL_TAG:
            raise RuntimeError(f"Unexpected protocol in {path}")
        cost_rows.append({key: payload.get(key) for key in (
            "scheme", "backbone", "mode", "task", "fold", "seed",
            "epochs_completed", "optimizer_updates", "trainable_parameters",
            "runtime_seconds", "max_gpu_memory_allocated_bytes",
        )})
    costs = pd.DataFrame(cost_rows)
    non_task_columns = [column for column in costs.columns if column != "task"]
    if costs[non_task_columns].isna().any().any():
        raise RuntimeError("Training-cost records are incomplete")
    if costs.loc[costs["mode"] == "stl", "task"].isna().any():
        raise RuntimeError("STL training-cost records lack endpoint identifiers")
    if costs.loc[costs["mode"] == "mtl", "task"].notna().any():
        raise RuntimeError("MTL training-cost records unexpectedly contain one endpoint")
    costs["task"] = costs["task"].fillna("ALL")
    costs.to_csv(output / "training_costs_all_runs.csv", index=False)
    costs.groupby(["scheme", "backbone", "mode"], as_index=False).agg(
        runs=("runtime_seconds", "size"), mean_epochs=("epochs_completed", "mean"),
        mean_updates=("optimizer_updates", "mean"), mean_runtime_seconds=("runtime_seconds", "mean"),
        total_gpu_hours=("runtime_seconds", lambda values: float(values.sum() / 3600.0)),
        max_gpu_memory_bytes=("max_gpu_memory_allocated_bytes", "max"),
        mean_trainable_parameters=("trainable_parameters", "mean"),
    ).to_csv(output / "training_cost_summary.csv", index=False)

    audit = {
        "protocol": PROTOCOL_TAG, "prediction_files": len(prediction_files),
        "metric_files": len(metric_files), "seed_averaged_rows": len(averaged),
        "paired_rows": len(paired), "bootstrap_samples": args.bootstrap_samples,
        "bootstrap_seed": args.bootstrap_seed,
    }
    (output / "aggregation_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
