#!/usr/bin/env python
"""Add DeepGCN-RT-tuned five-fold results to the existing PAGTN comparison report."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from update_all_models_summary import update_summary_sheet


TASKS = ("NP-KV", "SP-KV", "MP-KV", "P-KV", "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN")
MODELS = ("PAGTN-STL", "GCRI-MTL", "DeepGCN-RT-tuned")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(y: pd.Series, prediction: pd.Series) -> dict[str, float]:
    residual = prediction.to_numpy(dtype=float) - y.to_numpy(dtype=float)
    return {
        "n": len(y),
        "mae": mean_absolute_error(y, prediction),
        "median_ae": float(np.median(np.abs(residual))),
        "rmse": mean_squared_error(y, prediction) ** 0.5,
        "bias_pred_minus_true": float(residual.mean()),
        "r2": r2_score(y, prediction) if len(y) > 1 else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-root", type=Path, default=Path("../PAGTN"))
    parser.add_argument("--deepgcn-root", type=Path, default=Path("."))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("../PAGTN/outputs/reports/pagtn_mae_comparison"),
    )
    args = parser.parse_args()
    pagtn_root, deep_root = args.pagtn_root.resolve(), args.deepgcn_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    old_fold_path = output_dir / "PAGTN_STL_vs_GCRI_MTL_fold_metrics.csv"
    old_pooled_path = output_dir / "PAGTN_STL_vs_GCRI_MTL_pooled_metrics.csv"
    deep_oof_path = deep_root / "outputs/kfold_summary/all_oof_predictions.csv"
    deep_fold_path = deep_root / "outputs/kfold_summary/fold_metrics.csv"
    for path in (old_fold_path, old_pooled_path, deep_oof_path, deep_fold_path):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)

    existing_fold = pd.read_csv(old_fold_path)
    if set(existing_fold["model"]) != {"PAGTN-STL", "GCRI-MTL"} or len(existing_fold) != 80:
        raise ValueError("Existing fold comparison is not the expected 8 tasks x 5 folds x 2 models")
    deep_oof = pd.read_csv(deep_oof_path)
    recorded_deep_fold = pd.read_csv(deep_fold_path)
    deep_fold_rows, aligned_deep_frames = [], []

    for task in TASKS:
        for fold in range(5):
            deep = deep_oof[(deep_oof["task"] == task) & (deep_oof["fold"] == fold)].copy()
            pagtn_oof_path = (
                pagtn_root / "outputs/stl8_kfold" / task / f"fold{fold}"
                / f"{task}_oof_fold{fold}.csv"
            )
            pagtn = pd.read_csv(pagtn_oof_path)
            if deep["row_id"].duplicated().any() or pagtn["row_id"].duplicated().any():
                raise ValueError(f"{task} fold {fold}: duplicated row_id")
            if set(deep["row_id"].astype(int)) != set(pagtn["row_id"].astype(int)):
                raise ValueError(f"{task} fold {fold}: PAGTN/DeepGCN fold membership mismatch")
            paired = deep[["row_id", "ri", "prediction"]].merge(
                pagtn[["row_id", "y_true"]], on="row_id", validate="one_to_one"
            )
            # PAGTN exported the training tensor targets as float32, whereas the
            # DeepGCN OOF file retained the original CSV precision.  Accept only
            # float32-scale differences, then score every model against PAGTN's
            # exact y_true values for an apples-to-apples combined comparison.
            if not np.allclose(paired["ri"], paired["y_true"], rtol=0, atol=5e-4):
                raise ValueError(f"{task} fold {fold}: PAGTN/DeepGCN target mismatch")
            row = {"task": task, "fold": fold, "model": "DeepGCN-RT-tuned"}
            row.update(metrics(paired["y_true"], paired["prediction"]))
            deep_fold_rows.append(row)
            paired.insert(0, "fold", fold)
            paired.insert(0, "task", task)
            aligned_deep_frames.append(paired)

    deep_fold = pd.DataFrame(deep_fold_rows)
    aligned_deep = pd.concat(aligned_deep_frames, ignore_index=True)
    check = deep_fold.merge(
        recorded_deep_fold, on=["task", "fold"], suffixes=("_new", "_recorded"), validate="one_to_one"
    )
    if not np.allclose(check["mae_new"], check["mae_recorded"], rtol=0, atol=5e-4):
        raise ValueError("Recomputed DeepGCN fold MAEs differ from the authoritative aggregation")

    combined_fold = pd.concat([existing_fold, deep_fold], ignore_index=True)
    combined_fold["task"] = pd.Categorical(combined_fold["task"], TASKS, ordered=True)
    combined_fold["model"] = pd.Categorical(combined_fold["model"], MODELS, ordered=True)
    combined_fold = combined_fold.sort_values(["task", "fold", "model"]).reset_index(drop=True)
    combined_fold[["task", "model"]] = combined_fold[["task", "model"]].astype(str)

    existing_endpoint = pd.read_csv(old_pooled_path)
    existing_endpoint = existing_endpoint[existing_endpoint["scope"] == "endpoint"].copy()
    deep_pooled_rows = []
    for task in TASKS:
        frame = aligned_deep[aligned_deep["task"] == task]
        row = {"scope": "endpoint", "task": task, "model": "DeepGCN-RT-tuned"}
        row.update(metrics(frame["y_true"], frame["prediction"]))
        deep_pooled_rows.append(row)
    combined_endpoint = pd.concat([existing_endpoint, pd.DataFrame(deep_pooled_rows)], ignore_index=True)

    aggregate_rows = []
    for model in MODELS:
        endpoints = combined_endpoint[combined_endpoint["model"] == model]
        aggregate_rows.append({
            "scope": "macro", "task": "MACRO", "model": model,
            "n": int(endpoints["n"].sum()), "mae": endpoints["mae"].mean(),
            "median_ae": None, "rmse": None, "bias_pred_minus_true": None, "r2": None,
        })
        if model == "DeepGCN-RT-tuned":
            aggregate_rows.append({"scope": "micro", "task": "MICRO", "model": model, **metrics(aligned_deep["y_true"], aligned_deep["prediction"])})
        else:
            old_micro = pd.read_csv(old_pooled_path)
            old_micro = old_micro[(old_micro["scope"] == "micro") & (old_micro["model"] == model)]
            if len(old_micro) != 1:
                raise ValueError(f"Missing existing micro metrics for {model}")
            aggregate_rows.append(old_micro.iloc[0].to_dict())

    combined_endpoint["task"] = pd.Categorical(combined_endpoint["task"], TASKS, ordered=True)
    combined_endpoint["model"] = pd.Categorical(combined_endpoint["model"], MODELS, ordered=True)
    combined_endpoint = combined_endpoint.sort_values(["task", "model"]).reset_index(drop=True)
    combined_endpoint[["task", "model"]] = combined_endpoint[["task", "model"]].astype(str)
    combined_pooled = pd.concat([combined_endpoint, pd.DataFrame(aggregate_rows)], ignore_index=True)

    fivefold = (
        combined_fold.groupby(["task", "model"], sort=False, observed=True)
        .agg(n=("n", "sum"), folds=("fold", "count"), mae_mean=("mae", "mean"), mae_sd=("mae", "std"))
        .reset_index()
    )
    if len(fivefold) != 24 or not (fivefold["folds"] == 5).all():
        raise ValueError("Combined five-fold summary is incomplete")

    stem = "PAGTN_STL_vs_GCRI_MTL_vs_DeepGCN_RT"
    combined_fold.to_csv(output_dir / f"{stem}_fold_metrics.csv", index=False)
    combined_pooled.to_csv(output_dir / f"{stem}_pooled_metrics.csv", index=False)
    fivefold.to_csv(output_dir / f"{stem}_fivefold_summary.csv", index=False)
    workbook = output_dir / f"{stem}_fivefold_results.xlsx"
    notes = pd.DataFrame({
        "item": ["Purpose", "MAE summary", "SD", "Ordering", "Validation", "Models"],
        "description": [
            "Combined five-fold results; original PAGTN/GCRI source files are unchanged.",
            "mae_mean is the arithmetic mean of the five fold-specific MAEs.",
            "mae_sd is the sample standard deviation across five folds (ddof=1).",
            ", ".join(TASKS),
            "PAGTN and DeepGCN row IDs match exactly within every task/fold; float32-scale target differences were checked, and combined metrics use PAGTN y_true.",
            ", ".join(MODELS),
        ],
    })
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        fivefold.to_excel(writer, sheet_name="FiveFold_Summary", index=False)
        combined_fold.to_excel(writer, sheet_name="Fold_Metrics", index=False)
        combined_pooled.to_excel(writer, sheet_name="Pooled_Metrics", index=False)
        notes.to_excel(writer, sheet_name="Notes", index=False)

    original_workbook = output_dir / "PAGTN_STL_MTL_MAE_5fold_and_90_10.xlsx"
    extended_workbook = output_dir / "PAGTN_STL_MTL_DeepGCN_RT_MAE_5fold_and_90_10.xlsx"
    if not original_workbook.is_file():
        raise FileNotFoundError(original_workbook)
    shutil.copy2(original_workbook, extended_workbook)
    with pd.ExcelWriter(extended_workbook, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        fivefold.to_excel(writer, sheet_name="Combined_5Fold_Summary", index=False)
        combined_fold.to_excel(writer, sheet_name="Combined_Fold_Metrics", index=False)
        combined_pooled.to_excel(writer, sheet_name="Combined_Pooled", index=False)
        notes.to_excel(writer, sheet_name="DeepGCN_Notes", index=False)
    update_summary_sheet(extended_workbook)

    provenance = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {str(path): sha256(path) for path in (old_fold_path, old_pooled_path, deep_oof_path, deep_fold_path)},
        "outputs": {
            "fold_rows": len(combined_fold), "fivefold_summary_rows": len(fivefold),
            "endpoint_rows": len(combined_endpoint), "workbook": str(workbook),
            "extended_existing_workbook": str(extended_workbook),
        },
    }
    (output_dir / f"{stem}_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote {workbook}")
    print(f"Wrote {extended_workbook}")
    print(f"Fold rows: {len(combined_fold)}; five-fold summary rows: {len(fivefold)}")


if __name__ == "__main__":
    main()
