#!/usr/bin/env python
"""Validate and aggregate all paired three-seed, five-fold LOTO fits."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from protocol import (
    ARMS, DISPLAY, DISPLAY_ORDER, PROTOCOL, SEEDS, TASKS,
    atomic_json, load_case, load_manifest, read_json, require, sha256,
)

PREDICTION_COLUMNS = ("row_id", "inchi", "task", "y_true", "y_pred")
KEY_COLUMNS = ("row_id", "inchi", "task")
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 72
PREDICTION_DTYPES = {
    "row_id": "int64", "inchi": str, "task": str,
    "y_true": "float64", "y_pred": "float64",
}
RESAMPLING_SCOPE = (
    "Unstratified paired molecule bootstrap within each retained endpoint over all "
    "five outer folds. The same resampled test molecules are used for the two "
    "arms within each task pair."
)
INTERVAL_SCOPE = (
    "Unadjusted percentile 95% intervals, conditional on the fitted seed-averaged "
    "predictions. These intervals are descriptive. The seed-specific estimates "
    "describe refitting variation for the selected configurations."
)


def read_source(manifest):
    columns = ["inchi", *TASKS, *(f"{task}_value" for task in TASKS)]
    source = pd.read_csv(manifest["dataset"], usecols=columns, float_precision="round_trip")
    require(source.inchi.notna().all() and source.inchi.is_unique,
            "The original matrix must contain a unique InChI for each molecule.")
    for task in TASKS:
        require(source[task].isin([0, 1]).all(), f"Invalid observed-label mask for {task}.")
        observed = source.loc[source[task].eq(1), f"{task}_value"].to_numpy(dtype=np.float64)
        require(np.isfinite(observed).all(), f"Nonfinite observed RI in source for {task}.")
    return source


def expected_observations(source, case, test_ids):
    """Return exactly the observed retained targets in this outer test fold."""
    outer = source.loc[test_ids]
    expected = []
    for task in DISPLAY_ORDER:
        if task == case["omitted"]:
            continue
        observed = outer.loc[outer[task].eq(1)]
        require(len(observed) == case["counts"]["test"][task] and len(observed) > 0,
                f"Unexpected outer-test count for case {case['case_index']}, {task}.")
        expected.append(pd.DataFrame({
            "row_id": observed.index.to_numpy(dtype=np.int64),
            "inchi": observed.inchi.to_numpy(),
            "task": task,
            "y_true": observed[f"{task}_value"].to_numpy(dtype=np.float64),
        }))
    combined = pd.concat(expected, ignore_index=True).sort_values(
        list(KEY_COLUMNS), ignore_index=True
    )
    require(not combined.duplicated(list(KEY_COLUMNS)).any(),
            f"Duplicate original test-label identity for case {case['case_index']}.")
    return combined


def load_prediction(output_root, manifest_hash, run, case, expected):
    """Check run provenance and return predictions in exact original identity order."""
    directory = output_root / "runs" / run["run_key"]
    metric_path = directory / "metrics.json"
    prediction_path = directory / "predictions.csv"
    require(metric_path.is_file() and prediction_path.is_file(),
            f"Cannot aggregate missing metrics or predictions for {run['run_key']}.")
    metrics = read_json(metric_path)
    required = {field: run[field] for field in (
        "run_key", "run_index", "case_index", "omitted", "fold", "seed",
        "arm", "selected_config_sha256",
    )}
    required.update(
        protocol=PROTOCOL,
        status="COMPLETE",
        manifest_sha256=manifest_hash,
        split_sha256=case["split_sha256"],
        validation_counts=case["counts"]["validation"],
    )
    for field, value in required.items():
        require(field in metrics and metrics[field] == value,
                f"{run['run_key']}: metric provenance mismatch for {field}.")
    require(metrics.get("outer_test_evaluated") is True,
            f"{run['run_key']}: outer test was not evaluated.")
    require(metrics.get("predictions_sha256") == sha256(prediction_path),
            f"{run['run_key']}: prediction artifact hash mismatch.")

    predictions = pd.read_csv(prediction_path, dtype=PREDICTION_DTYPES, float_precision="round_trip")
    require(set(predictions.columns) == set(PREDICTION_COLUMNS),
            f"{run['run_key']}: unexpected prediction columns.")
    require(len(predictions) == len(expected),
            f"{run['run_key']}: unexpected prediction count.")
    ordered = predictions.sort_values(list(KEY_COLUMNS), ignore_index=True)
    for column in KEY_COLUMNS:
        require(np.array_equal(ordered[column].to_numpy(), expected[column].to_numpy()),
                f"{run['run_key']}: prediction identities differ from the observed outer test ({column}).")
    require(np.array_equal(ordered.y_true.to_numpy(), expected.y_true.to_numpy()),
            f"{run['run_key']}: target values differ from the immutable source.")
    values = ordered.y_pred.to_numpy()
    require(np.isfinite(values).all(), f"{run['run_key']}: nonfinite prediction.")
    return values


def prediction_column(arm, seed):
    return f"{arm}_prediction_{seed}"


def case_predictions(manifest, manifest_hash, case, runs, source, output_root):
    splits = load_case(manifest, case)
    expected = expected_observations(source, case, splits["test"])
    require(len(runs) == len(ARMS) * len(SEEDS) and
            {(run["arm"], run["seed"]) for run in runs} ==
            {(arm, seed) for arm in ARMS for seed in SEEDS},
            f"Paired runs are incomplete for case {case['case_index']}.")
    for run in runs:
        require(run["fold"] == case["fold"] and run["omitted"] == case["omitted"],
                f"Unexpected run identity for case {case['case_index']}.")
        expected[prediction_column(run["arm"], run["seed"])] = load_prediction(
            output_root, manifest_hash, run, case, expected
        )
    expected["fold"] = case["fold"]
    return expected


def summarize_errors(frame):
    """Average predictions within each arm first, then take absolute errors."""
    target = frame.y_true.to_numpy(dtype=np.float64)
    error_vectors = {}
    for arm in ARMS:
        prediction = frame[[prediction_column(arm, seed) for seed in SEEDS]].to_numpy()
        error_vectors[arm] = {
            seed: np.abs(target - prediction[:, i]) for i, seed in enumerate(SEEDS)
        }
        error_vectors[arm]["averaged"] = np.abs(target - prediction.mean(axis=1))
    delta = error_vectors["omission"]["averaged"] - error_vectors["full"]["averaged"]
    seed_deltas = {
        f"seed_{seed}_delta_mae": float(
            (error_vectors["omission"][seed] - error_vectors["full"][seed]).mean()
        )
        for seed in SEEDS
    }
    result = {
        "observed_test_labels": len(frame),
        "full_mae": float(error_vectors["full"]["averaged"].mean()),
        "omission_mae": float(error_vectors["omission"]["averaged"].mean()),
        "delta_mae_omission_minus_full": float(delta.mean()),
        **seed_deltas,
        "seed_delta_mae_min": min(seed_deltas.values()),
        "seed_delta_mae_max": max(seed_deltas.values()),
    }
    return result, delta


def paired_interval(delta, resamples, rng):
    """Resample paired per-molecule error differences with bounded memory."""
    require(len(delta) > 0 and np.isfinite(delta).all(), "Bootstrap input must be finite and nonempty.")
    require(resamples > 0, "Bootstrap count must be positive.")
    n = len(delta)
    # Bound indices plus sampled float64 errors to about 12 MB per iteration.
    chunk = max(1, min(resamples, 1_000_000 // n))
    averages = np.empty(resamples, dtype=np.float64)
    for start in range(0, resamples, chunk):
        end = min(start + chunk, resamples)
        indices = rng.integers(0, n, size=(end - start, n), dtype=np.int32)
        averages[start:end] = delta[indices].mean(axis=1)
    limits = np.quantile(averages, [0.025, 0.975])
    return float(limits[0]), float(limits[1])


def summarize_omission(source, pooled, omitted, resamples):
    pooled_rows, fold_rows = [], []
    for retained in DISPLAY_ORDER:
        if retained == omitted:
            continue
        frame = pooled.loc[pooled.task.eq(retained)].sort_values("row_id")
        ids = np.flatnonzero(source[retained].eq(1).to_numpy())
        require(np.array_equal(frame.row_id.to_numpy(), ids),
                f"Pooled outer-test observations are incomplete for {omitted} -> {retained}.")
        require(set(frame.fold) == set(range(5)), f"Missing outer fold for {omitted} -> {retained}.")
        identity = {"omitted_task": DISPLAY[omitted], "retained_task": DISPLAY[retained]}
        summary, delta = summarize_errors(frame)
        rng = np.random.default_rng(np.random.SeedSequence([
            BOOTSTRAP_SEED, TASKS.index(omitted), TASKS.index(retained),
        ]))
        lower, upper = paired_interval(delta, resamples, rng)
        pooled_rows.append({**identity, **summary, "ci95_low": lower, "ci95_high": upper})
        for fold in range(5):
            fold_summary, _ = summarize_errors(frame.loc[frame.fold.eq(fold)])
            fold_rows.append({**identity, "outer_fold": fold, **fold_summary})
    return pooled_rows, fold_rows


def write_report(destination, manifest, manifest_hash, pooled_rows, fold_rows, resamples):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        stage = Path(temporary) / destination.name
        stage.mkdir()
        pooled = "matched_loto_56_pairs.csv"
        folds = "matched_loto_fold_metrics.csv"
        pd.DataFrame(pooled_rows).to_csv(stage / pooled, index=False)
        pd.DataFrame(fold_rows).to_csv(stage / folds, index=False)
        artifacts = {file: sha256(stage / file) for file in (pooled, folds)}
        atomic_json(stage / "REPORT_COMPLETE.json", {
            "status": "PASS" if resamples == BOOTSTRAP_RESAMPLES else "NONSTANDARD_BOOTSTRAP_COUNT",
            "protocol": PROTOCOL,
            "manifest_sha256": manifest_hash,
            "dataset_sha256": manifest["dataset_sha256"],
            "combined_split_sha256": manifest["combined_split_sha256"],
            "fits": len(manifest["runs"]),
            "task_pairs": len(pooled_rows),
            "folds": 5,
            "seeds": list(SEEDS),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_resamples": resamples,
            "resampling": RESAMPLING_SCOPE,
            "interval_scope": INTERVAL_SCOPE,
            "estimand": (
                "Pooled outer-test MAE after omission minus matched-full MAE in RI units, "
                "after averaging predictions over the three seeds in each arm. "
                "The comparison uses identical test targets and a matched training pool "
                "for each omission. The matched training pool can differ between omissions."
            ),
            "artifact_sha256": artifacts,
        })
        require(not destination.exists(), f"Refusing to replace existing report: {destination}")
        stage.rename(destination)


def aggregate(manifest_path, output_root, report_dir=None, bootstrap_resamples=BOOTSTRAP_RESAMPLES):
    manifest_path = Path(manifest_path).resolve()
    output_root = Path(output_root).resolve()
    destination = Path(report_dir).resolve() if report_dir else output_root / "report"
    require(bootstrap_resamples > 0, "Bootstrap count must be positive.")
    require(not destination.exists(), f"Refusing to replace existing report: {destination}")
    manifest = load_manifest(manifest_path)
    manifest_hash = sha256(manifest_path)
    source = read_source(manifest)
    runs_by_case = {case["case_index"]: [] for case in manifest["cases"]}
    for run in manifest["runs"]:
        runs_by_case[run["case_index"]].append(run)

    pooled_rows, fold_rows = [], []
    for omitted in DISPLAY_ORDER:
        cases = sorted(
            (case for case in manifest["cases"] if case["omitted"] == omitted),
            key=lambda case: case["fold"],
        )
        require([case["fold"] for case in cases] == list(range(5)),
                f"Incorrect fold coverage for {omitted}.")
        pooled = pd.concat([
            case_predictions(
                manifest, manifest_hash, case, runs_by_case[case["case_index"]], source, output_root
            )
            for case in cases
        ], ignore_index=True)
        summary, folds = summarize_omission(source, pooled, omitted, bootstrap_resamples)
        pooled_rows.extend(summary)
        fold_rows.extend(folds)
    require(len(pooled_rows) == 56 and len(fold_rows) == 280, "Incorrect ordered-pair coverage.")
    write_report(destination, manifest, manifest_hash, pooled_rows, fold_rows, bootstrap_resamples)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, help="Defaults to OUTPUT_ROOT/report.")
    parser.add_argument(
        "--bootstrap-resamples", type=int, default=BOOTSTRAP_RESAMPLES,
        help="Use the default 10,000 for production. Other counts do not produce a PASS marker.",
    )
    args = parser.parse_args()
    print(aggregate(args.manifest, args.output_root, args.report_dir, args.bootstrap_resamples))


if __name__ == "__main__":
    main()
