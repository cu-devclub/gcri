#!/usr/bin/env python
"""Audit corrected outer-test predictions and build the LOTO transfer matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from protocol import (
    DATASET_SHA256, DISPLAY_ORDER, FULL_REFERENCE_PROTOCOL, PROTOCOL,
    SPLIT_SHA256, TASK_ORDER,
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_prediction_frame(frame: pd.DataFrame, fold: int, description: str) -> None:
    required = {"fold", "partition", "row_id", "task", "y_true", "y_pred", "mask"}
    if not required.issubset(frame.columns):
        raise RuntimeError(f"{description}: missing columns {sorted(required - set(frame.columns))}")
    if not (frame["fold"].astype(int) == fold).all():
        raise RuntimeError(f"{description}: fold identity mismatch")
    if set(frame["partition"]) != {"outer_test"}:
        raise RuntimeError(f"{description}: predictions are not terminal outer-test predictions")
    if not (frame["mask"].astype(int) == 1).all():
        raise RuntimeError(f"{description}: labeled file contains unobserved targets")
    if frame.duplicated(["task", "row_id"]).any():
        raise RuntimeError(f"{description}: duplicate endpoint/molecule identities")


def load_full(root: Path) -> tuple[pd.DataFrame, dict[str, str]]:
    frames, hashes = [], {}
    for fold in range(5):
        directory = root / f"fold{fold}"
        metrics_path = directory / "outer_test_metrics.json"
        prediction_path = directory / "outer_test_predictions_labeled.csv"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if not (
            metrics.get("protocol") == FULL_REFERENCE_PROTOCOL
            and metrics.get("fold") == fold
            and metrics.get("dataset_sha256") == DATASET_SHA256
            and metrics.get("split_sha256") == SPLIT_SHA256
            and metrics.get("outer_test_used_for_model_selection") is False
        ):
            raise RuntimeError(f"Corrected full-model provenance failed: {directory}")
        frame = pd.read_csv(prediction_path)
        audit_prediction_frame(frame, fold, f"full fold {fold}")
        frames.append(frame)
        hashes[str(prediction_path)] = file_sha256(prediction_path)
    result = pd.concat(frames, ignore_index=True)
    if len(result) != 56_952 or result.duplicated(["task", "row_id"]).any():
        raise RuntimeError("Corrected full-model outer-test coverage is not exactly 56,952 labels")
    if set(result["task"]) != set(TASK_ORDER):
        raise RuntimeError("Corrected full-model endpoint set mismatch")
    return result, hashes


def load_ablation(root: Path, source: str) -> tuple[pd.DataFrame, dict[str, str]]:
    frames, hashes = [], {}
    for fold in range(5):
        directory = root / f"minus_{source}" / f"fold{fold}"
        marker = json.loads((directory / "COMPLETE.json").read_text(encoding="utf-8"))
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((directory / "outer_test_metrics.json").read_text(encoding="utf-8"))
        valid = (
            marker.get("status") == "COMPLETE"
            and marker.get("protocol") == PROTOCOL
            and marker.get("omitted_task") == source
            and marker.get("fold") == fold
            and marker.get("dataset_sha256") == DATASET_SHA256
            and marker.get("split_sha256") == SPLIT_SHA256
            and marker.get("outer_test_used_for_model_selection") is False
            and config.get("training_objective_change")
            == "omitted source endpoint has zero training-loss weight"
            and config.get("checkpoint_selection")
            == "unweighted macro inner-validation MAE over seven retained endpoints"
            and metrics.get("outer_test_used_for_model_selection") is False
        )
        if not valid:
            raise RuntimeError(f"LOTO completion/provenance audit failed: {directory}")
        prediction_path = directory / "outer_test_predictions_labeled.csv"
        frame = pd.read_csv(prediction_path)
        audit_prediction_frame(frame, fold, f"minus {source}, fold {fold}")
        frames.append(frame)
        hashes[str(prediction_path)] = file_sha256(prediction_path)
    result = pd.concat(frames, ignore_index=True)
    if len(result) != 56_952 or result.duplicated(["task", "row_id"]).any():
        raise RuntimeError(f"{source}: LOTO outer-test coverage is not exactly 56,952 labels")
    return result, hashes


def bootstrap_interval(differences: np.ndarray, n_bootstrap: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(differences)
    estimates = np.empty(n_bootstrap, dtype=np.float64)
    batch = max(1, min(100, int(5_000_000 / max(1, n))))
    for start in range(0, n_bootstrap, batch):
        stop = min(n_bootstrap, start + batch)
        indices = rng.integers(0, n, size=(stop - start, n))
        estimates[start:stop] = differences[indices].mean(axis=1)
    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)


def draw_heatmap(summary: pd.DataFrame, output: Path) -> None:
    matrix = summary.pivot(index="target_task", columns="source_task", values="transfer_mae")
    matrix = matrix.reindex(index=DISPLAY_ORDER, columns=DISPLAY_ORDER)
    significant = summary.assign(
        excludes_zero=(summary["ci_low"] > 0) | (summary["ci_high"] < 0)
    ).pivot(index="target_task", columns="source_task", values="excludes_zero")
    significant = significant.reindex(index=DISPLAY_ORDER, columns=DISPLAY_ORDER)
    values = matrix.to_numpy(float)
    finite = np.abs(values[np.isfinite(values)])
    limit = float(finite.max()) if len(finite) else 1.0
    if limit == 0:
        limit = 1.0
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#d9d9d9")
    figure, axis = plt.subplots(figsize=(7.4, 6.3), constrained_layout=True)
    image = axis.imshow(values, cmap=cmap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit))
    axis.set_xticks(range(8), labels=DISPLAY_ORDER, rotation=45, ha="right")
    axis.set_yticks(range(8), labels=DISPLAY_ORDER)
    axis.set_xlabel("Source endpoint omitted from joint training")
    axis.set_ylabel("Retained target endpoint evaluated")
    for row in range(8):
        for column in range(8):
            value = values[row, column]
            if not np.isfinite(value):
                axis.text(column, row, "--", ha="center", va="center", color="#666666")
                continue
            star = "*" if bool(significant.iloc[row, column]) else ""
            color = "white" if abs(value) > 0.55 * limit else "#17202a"
            axis.text(column, row, f"{value:.1f}{star}", ha="center", va="center", fontsize=8, color=color)
    bar = figure.colorbar(image, ax=axis, shrink=0.82, pad=0.03)
    bar.set_label(r"$A_{s\rightarrow t}=\mathrm{MAE}_{-s,t}-\mathrm{MAE}_{full,t}$ (RI units)")
    axis.text(
        0.0, -0.24,
        "Blue: beneficial source   Red: detrimental source   * unadjusted 95% CI excludes zero",
        transform=axis.transAxes, fontsize=8.5,
    )
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        figure.savefig(output / f"task_transfer_outer_test_heatmap.{extension}", dpi=400, bbox_inches="tight")
    plt.close(figure)


def self_test() -> None:
    rows = []
    for target_index, target in enumerate(DISPLAY_ORDER):
        for source_index, source in enumerate(DISPLAY_ORDER):
            value = np.nan if source == target else (source_index - target_index) / 10
            rows.append({
                "source_task": source,
                "target_task": target,
                "transfer_mae": value,
                "ci_low": value - 0.01 if np.isfinite(value) else np.nan,
                "ci_high": value + 0.01 if np.isfinite(value) else np.nan,
            })
    with tempfile.TemporaryDirectory(prefix="pagtn_loto_outer_plot_") as temporary:
        destination = Path(temporary)
        draw_heatmap(pd.DataFrame(rows), destination)
        if not all((destination / f"task_transfer_outer_test_heatmap.{ext}").stat().st_size > 0 for ext in ("png", "pdf", "svg")):
            raise RuntimeError("Heatmap export self-test failed")
    test = np.arange(10, dtype=float)
    low, high = bootstrap_interval(test, 100, 72)
    if not (low <= test.mean() <= high):
        raise RuntimeError("Bootstrap self-test failed")
    print("LOTO outer-test aggregation self-test PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-root", type=Path, default=Path("outputs/mtl8_outer_test_cv_first30_v2"))
    parser.add_argument("--ablation-root", type=Path, default=Path("outputs/task_transfer_outer_cv_v2"))
    parser.add_argument("--output", type=Path, default=Path("outputs/task_transfer_outer_cv_v2/summary"))
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return

    full, full_hashes = load_full(args.full_root.resolve())
    ablations, ablation_hashes = {}, {}
    for source in TASK_ORDER:
        ablations[source], hashes = load_ablation(args.ablation_root.resolve(), source)
        ablation_hashes.update(hashes)

    rows = []
    for target_index, target in enumerate(DISPLAY_ORDER):
        full_target = full.loc[full["task"] == target, ["fold", "row_id", "y_true", "y_pred"]].copy()
        full_target = full_target.rename(columns={"y_pred": "full_prediction"})
        for source_index, source in enumerate(DISPLAY_ORDER):
            if source == target:
                rows.append({
                    "source_task": source, "target_task": target, "n": int(len(full_target)),
                    "full_mae": np.nan, "minus_source_mae": np.nan,
                    "transfer_mae": np.nan, "ci_low": np.nan, "ci_high": np.nan,
                    "fold_effects": None, "fold_sign_agreement": np.nan,
                })
                continue
            omitted = ablations[source].loc[
                ablations[source]["task"] == target,
                ["fold", "row_id", "y_true", "y_pred"],
            ].rename(columns={"y_true": "minus_truth", "y_pred": "minus_prediction"})
            paired = full_target.merge(omitted, on=["fold", "row_id"], validate="one_to_one")
            if len(paired) != len(full_target) or not np.allclose(
                paired["y_true"], paired["minus_truth"], atol=1e-5, rtol=1e-7
            ):
                raise RuntimeError(f"Paired identity/truth audit failed for {source} -> {target}")
            full_error = np.abs(paired["y_true"].to_numpy() - paired["full_prediction"].to_numpy())
            minus_error = np.abs(paired["y_true"].to_numpy() - paired["minus_prediction"].to_numpy())
            difference = minus_error - full_error
            low, high = bootstrap_interval(
                difference, args.bootstrap, args.seed + 100 * target_index + source_index
            )
            fold_effects = [
                float(difference[paired["fold"].to_numpy(int) == fold].mean())
                for fold in range(5)
            ]
            mean_effect = float(difference.mean())
            rows.append({
                "source_task": source,
                "target_task": target,
                "n": int(len(paired)),
                "full_mae": float(full_error.mean()),
                "minus_source_mae": float(minus_error.mean()),
                "transfer_mae": mean_effect,
                "ci_low": low,
                "ci_high": high,
                "fold_effects": json.dumps(fold_effects),
                "fold_sign_agreement": float(np.mean(np.sign(fold_effects) == np.sign(mean_effect))),
            })

    summary = pd.DataFrame(rows)
    summary["source_task"] = pd.Categorical(summary["source_task"], DISPLAY_ORDER, ordered=True)
    summary["target_task"] = pd.Categorical(summary["target_task"], DISPLAY_ORDER, ordered=True)
    summary = summary.sort_values(["target_task", "source_task"]).reset_index(drop=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "task_transfer_outer_test_matrix_long.csv", index=False)
    summary.pivot(index="target_task", columns="source_task", values="transfer_mae").reindex(
        index=DISPLAY_ORDER, columns=DISPLAY_ORDER
    ).to_csv(output / "task_transfer_outer_test_matrix.csv")
    draw_heatmap(summary, output)
    audit = {
        "status": "PASS",
        "protocol": PROTOCOL,
        "reference_protocol": FULL_REFERENCE_PROTOCOL,
        "prediction_partition": "outer_test",
        "outer_test_used_for_model_selection": False,
        "definition": "transfer_mae = MAE_minus_source - MAE_full",
        "positive_interpretation": "omitted source was beneficial to the retained target",
        "negative_interpretation": "omitted source was detrimental to the retained target",
        "diagonal_interpretation": "undefined because the omitted endpoint receives no training signal",
        "bootstrap_unit": "molecule within endpoint",
        "bootstrap_resamples": args.bootstrap,
        "bootstrap_seed": args.seed,
        "intervals": "unadjusted percentile 95% confidence intervals",
        "complete_ablation_folds": 40,
        "full_reference_prediction_sha256": full_hashes,
        "ablation_prediction_sha256": ablation_hashes,
    }
    (output / "aggregation_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
