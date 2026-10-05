#!/usr/bin/env python
"""Aggregate verified DeepGCN MTL/STL outer-test predictions and metrics."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from outer_test_cv_common import DISPLAY_TASK_ORDER, TRAINING_PROTOCOL


def summarize(frame: pd.DataFrame, model: str) -> list[dict]:
    rows = []
    prediction_col = "y_pred" if "y_pred" in frame else "prediction"
    truth_col = "y_true" if "y_true" in frame else "ri"
    frame = frame.copy()
    frame["absolute_error"] = (frame[truth_col] - frame[prediction_col]).abs()
    for task in DISPLAY_TASK_ORDER:
        subset = frame.loc[frame["task"] == task]
        fold_mae = subset.groupby("fold")["absolute_error"].mean()
        if len(fold_mae) != 5:
            raise RuntimeError(f"{model} {task}: expected five fold metrics")
        rows.append({
            "model": model, "task": task, "n": int(len(subset)),
            "pooled_outer_test_mae": float(subset["absolute_error"].mean()),
            "fold_mean_mae": float(fold_mae.mean()),
            "fold_sd_mae": float(fold_mae.std(ddof=1)),
        })
    return rows


def main() -> None:
    root = Path("outputs/deepgcn_outer_test_cv_noprune_v2")
    mtl_frames, stl_frames = [], []
    split_hashes = {"mtl": set(), "stl": set()}
    for fold in range(5):
        directory = root / "mtl" / f"fold{fold}"
        metrics = json.loads((directory / "outer_test_metrics.json").read_text())
        if metrics.get("protocol") != TRAINING_PROTOCOL or metrics.get("outer_test_used_for_model_selection") is not False:
            raise RuntimeError(f"MTL fold {fold}: invalid provenance")
        split_hashes["mtl"].add(metrics["split_sha256"])
        mtl_frames.append(pd.read_csv(directory / "outer_test_predictions_labeled.csv"))
    for task in DISPLAY_TASK_ORDER:
        for fold in range(5):
            directory = root / "stl" / task / f"fold{fold}"
            metrics = json.loads((directory / "outer_test_metrics.json").read_text())
            if metrics.get("protocol") != TRAINING_PROTOCOL or metrics.get("outer_test_used_for_model_selection") is not False:
                raise RuntimeError(f"STL {task} fold {fold}: invalid provenance")
            split_hashes["stl"].add(metrics["split_sha256"])
            stl_frames.append(pd.read_csv(directory / "outer_test_predictions.csv"))
    mtl = pd.concat(mtl_frames, ignore_index=True)
    stl = pd.concat(stl_frames, ignore_index=True)
    for model, frame in (("DeepGCN-RT-MTL", mtl), ("DeepGCN-STL matched", stl)):
        duplicates = frame.duplicated(["task", "row_id"], keep=False)
        if duplicates.any():
            raise RuntimeError(f"{model}: duplicate outer-test task/row predictions")
    output = root / "aggregate"
    output.mkdir(parents=True, exist_ok=True)
    mtl.to_csv(output / "deepgcn_mtl_outer_test_predictions.csv", index=False)
    stl.to_csv(output / "deepgcn_stl_outer_test_predictions.csv", index=False)
    summary = pd.DataFrame(
        summarize(mtl, "DeepGCN-RT-MTL") + summarize(stl, "DeepGCN-STL matched")
    )
    summary.to_csv(output / "deepgcn_outer_test_summary.csv", index=False)
    manifest = {
        "status": "COMPLETE", "protocol": TRAINING_PROTOCOL,
        "mtl_fold_count": 5, "stl_endpoint_fold_count": 40,
        "mtl_prediction_rows": int(len(mtl)), "stl_prediction_rows": int(len(stl)),
        "mtl_split_sha256": sorted(split_hashes["mtl"]),
        "stl_split_sha256": sorted(split_hashes["stl"]),
        "summary": summary.to_dict(orient="records"),
    }
    (output / "aggregate_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
