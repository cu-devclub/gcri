#!/usr/bin/env python
"""Read-only provenance and OOF integrity audit for the 180 fixed runs.

This audit does not load model checkpoints or modify any training artifact.
Targets are compared after float32 conversion, matching the training tensors.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from protocol import (
    CANDIDATE_SOURCE_SHA256, DATASET_SHA256, FINAL_SEEDS,
    INTERNAL_TASK_ORDER, PROTOCOL_TAG, SPLIT_SCHEMES,
    load_fixed_config, run_key, sha256, split_expected_hash,
)


PARTITIONS = ("inner_train", "inner_val", "outer_test")
IDENTITY_FIELDS = ("scheme", "backbone", "mode", "task", "fold", "seed")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def partitions(split: dict, total: int, context: str) -> list[dict[str, np.ndarray]]:
    require(split.get("total_rows") == total and len(split.get("folds", [])) == 5,
            f"{context}: split size/fold mismatch")
    result = []
    outer = []
    for index, fold in enumerate(split["folds"]):
        require(fold.get("fold", index) == index, f"{context}: fold index mismatch")
        parts = {}
        for name in PARTITIONS:
            raw = fold[f"{name}_row_ids"]
            values = np.asarray(raw)
            require(np.issubdtype(values.dtype, np.integer),
                    f"{context}/{index}/{name}: non-integer row IDs")
            values = values.astype(np.int64)
            require(len(values) == len(np.unique(values)),
                    f"{context}/{index}/{name}: duplicate row IDs")
            require(len(values) > 0 and values.min() >= 0 and values.max() < total,
                    f"{context}/{index}/{name}: invalid row IDs")
            parts[name] = values
        merged = np.concatenate(list(parts.values()))
        require(len(merged) == total and len(np.unique(merged)) == total,
                f"{context}/{index}: partition overlap or missing rows")
        outer.extend(parts["outer_test"].tolist())
        result.append(parts)
    require(len(outer) == total and len(set(outer)) == total,
            f"{context}: outer folds do not partition all molecules exactly once")
    return result


def source_warnings() -> list[str]:
    source = Path(__file__).resolve().parent / "train_pagtn_fixed.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    constructors = []
    seeds = []
    for node in ast.walk(main):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"PAGTNLightning", "PAGTNSingleTaskLightning"}:
                constructors.append(node.lineno)
            elif node.func.id == "seed_everything":
                seeds.append(node.lineno)
    warnings = []
    if constructors and (not seeds or min(seeds) > min(constructors)):
        warnings.append(
            "PAGTN source calls seed_everything after eager model construction. "
            "The recorded seed 72 controls subsequent training randomness but does not "
            "establish a reproducible initialization. These are single-fit predictions; "
            "do not describe PAGTN as using a verified seed-72 initialization. "
            "This qualification does not itself invalidate OOF prediction integrity."
        )
    warnings.append(
        "Run configs do not record training-source hashes; current source inspection "
        "cannot establish the exact historical source revision. Checkpoints are checked "
        "for existence and nonzero size, without loading or reconstructing their models."
    )
    return warnings


def audit(args: argparse.Namespace) -> dict:
    pagtn = args.pagtn_root.resolve()
    root = args.run_root.resolve()
    frozen = args.fixed_config.resolve()
    config = load_fixed_config(frozen)
    fixed_hash = sha256(frozen)
    hashes: dict[Path, str] = {}

    def digest(path: Path) -> str:
        path = path.resolve()
        if path not in hashes:
            require(path.is_file(), f"Missing input: {path}")
            hashes[path] = sha256(path)
        return hashes[path]

    candidate = pagtn / "src" / "nested_review_v1" / "candidates.json"
    require(digest(candidate) == CANDIDATE_SOURCE_SHA256, "Candidate-source hash mismatch")
    combined_path = pagtn / "data" / "multi_task_8RI_NIST_midpolar_full.csv"
    require(digest(combined_path) == DATASET_SHA256, "Combined-dataset hash mismatch")
    combined = pd.read_csv(combined_path).reset_index(drop=True)
    require(len(combined) == 45718, "Unexpected combined-dataset size")
    require({"inchi", *INTERNAL_TASK_ORDER,
             *(f"{task}_value" for task in INTERNAL_TASK_ORDER)} <= set(combined),
            "Combined CSV lacks identity, mask, or target columns")
    require(combined["inchi"].notna().all() and not combined["inchi"].duplicated().any(),
            "Combined InChI identifiers are incomplete or repeated")
    for task in INTERNAL_TASK_ORDER:
        require(combined[task].isin([0, 1]).all(), f"{task}: nonbinary availability mask")
        observed = combined.loc[combined[task] == 1, f"{task}_value"].to_numpy(dtype=float)
        require(np.isfinite(observed).all(), f"{task}: nonfinite observed target")

    with args.run_manifest.resolve().open(newline="", encoding="utf-8") as handle:
        manifest = list(csv.DictReader(handle))
    expected_manifest = []
    for scheme in SPLIT_SCHEMES:
        for backbone in ("pagtn", "deepgcn"):
            for mode, task in [("mtl", None), *(("stl", t) for t in INTERNAL_TASK_ORDER)]:
                for fold in range(5):
                    for seed in FINAL_SEEDS:
                        expected_manifest.append({
                            "run_index": str(len(expected_manifest)),
                            "run_key": run_key(backbone, scheme, mode, fold, seed, task),
                            "scheme": scheme, "backbone": backbone, "mode": mode,
                            "task": task or "ALL", "fold": str(fold), "seed": str(seed),
                        })
    require(manifest == expected_manifest, "Run manifest differs from all 180 frozen run identities/order")

    # Resolve combined split paths from MTL configs, then validate their frozen hashes.
    scheme_splits = {}
    scheme_parts = {}
    for scheme in SPLIT_SCHEMES:
        reference = root / scheme / "pagtn" / "mtl" / "ALL" / "fold_0" / "seed_72" / "config.json"
        split_path = Path(read_json(reference)["split"]).resolve()
        require(digest(split_path) == split_expected_hash(scheme), f"{scheme}: combined split hash mismatch")
        split = read_json(split_path)
        require(split.get("dataset_sha256") == DATASET_SHA256 and
                tuple(split.get("task_order", ())) == INTERNAL_TASK_ORDER,
                f"{scheme}: combined split dataset/task identity mismatch")
        scheme_splits[scheme] = split_path
        scheme_parts[scheme] = partitions(split, len(combined), scheme)
        for fold, parts in enumerate(scheme_parts[scheme]):
            for part, ids in parts.items():
                expected_counts = combined.iloc[ids][list(INTERNAL_TASK_ORDER)].sum().astype(int).to_dict()
                recorded_counts = split["folds"][fold].get(f"{part}_label_counts")
                require(recorded_counts == expected_counts, f"{scheme}/{fold}/{part}: stored endpoint counts differ")

    endpoint_frames: dict[str, pd.DataFrame] = {}
    endpoint_paths: dict[str, Path] = {}
    endpoint_parts: dict[tuple[str, str], list[dict[str, np.ndarray]]] = {}
    endpoint_split_paths: dict[tuple[str, str], Path] = {}
    for task in INTERNAL_TASK_ORDER:
        path = pagtn / "data" / "single-tasks-8task-full" / f"{task}_single_task.csv"
        endpoint_paths[task] = path.resolve()
        endpoint = pd.read_csv(path).reset_index(drop=True)
        require({"inchi", "ri"} <= set(endpoint) and endpoint["inchi"].notna().all()
                and not endpoint["inchi"].duplicated().any(), f"{task}: invalid endpoint identities")
        expected = combined.loc[combined[task] == 1, ["inchi", f"{task}_value"]].set_index("inchi")
        actual = endpoint.set_index("inchi")
        require(set(expected.index) == set(actual.index), f"{task}: endpoint availability differs from combined CSV")
        expected_truth = expected.loc[actual.index, f"{task}_value"].to_numpy(dtype=np.float32)
        actual_truth = actual["ri"].to_numpy(dtype=np.float32)
        require(np.isfinite(actual_truth).all() and np.array_equal(actual_truth, expected_truth),
                f"{task}: endpoint targets differ from combined CSV after tensor conversion")
        endpoint_frames[task] = endpoint
        for scheme in SPLIT_SCHEMES:
            reference = root / scheme / "pagtn" / "stl" / task / "fold_0" / "seed_72" / "config.json"
            split_path = Path(read_json(reference)["split"]).resolve()
            split = read_json(split_path)
            require(split.get("task") == task and split.get("scheme") == scheme and
                    split.get("single_task_csv_sha256") == digest(path) and
                    split.get("combined_dataset_sha256") == DATASET_SHA256 and
                    split.get("combined_split_sha256") == split_expected_hash(scheme),
                    f"{scheme}/{task}: endpoint manifest provenance mismatch")
            parts = partitions(split, len(endpoint), f"{scheme}/{task}")
            for fold, local_parts in enumerate(parts):
                for name, ids in local_parts.items():
                    selected = combined.iloc[scheme_parts[scheme][fold][name]]
                    expected_inchis = set(selected.loc[selected[task] == 1, "inchi"])
                    require(set(endpoint.iloc[ids]["inchi"]) == expected_inchis,
                            f"{scheme}/{task}/{fold}/{name}: molecular partition differs from parent split")
            endpoint_parts[(scheme, task)] = parts
            endpoint_split_paths[(scheme, task)] = split_path

    expected_files = {name: set() for name in ("config.json", "metrics.json", "outer_test_predictions.csv")}
    all_predictions = []
    run_rows = []
    for row in manifest:
        scheme, backbone, mode, task = (row[key] for key in ("scheme", "backbone", "mode", "task"))
        fold, seed = int(row["fold"]), int(row["seed"])
        directory = root / scheme / backbone / mode / task / f"fold_{fold}" / f"seed_{seed}"
        for name in expected_files:
            expected_files[name].add((directory / name).resolve())
        run_config = read_json(directory / "config.json")
        metric = read_json(directory / "metrics.json")
        tasks = INTERNAL_TASK_ORDER if mode == "mtl" else (task,)
        expected_identity = {
            "protocol": PROTOCOL_TAG, "run_key": row["run_key"], "candidate_id": 4,
            "scheme": scheme, "backbone": backbone, "mode": mode,
            "task": None if mode == "mtl" else task, "fold": fold, "seed": seed,
        }
        for label, payload in (("config", run_config), ("metrics", metric)):
            require(all(payload.get(key) == value for key, value in expected_identity.items()),
                    f"{row['run_key']}: {label} identity mismatch")
            require(payload.get("fixed_config_sha256") == fixed_hash,
                    f"{row['run_key']}: {label} frozen-config hash mismatch")
        require(run_config.get("params") == config[backbone] and
                run_config.get("training") == config["training"],
                f"{row['run_key']}: fixed architecture/training factors differ")
        require(digest(Path(run_config["fixed_config"])) == fixed_hash,
                f"{row['run_key']}: referenced fixed config changed")
        csv_path = combined_path.resolve() if mode == "mtl" else endpoint_paths[task]
        split_path = scheme_splits[scheme] if mode == "mtl" else endpoint_split_paths[(scheme, task)]
        require(Path(run_config["csv"]).resolve() == csv_path and
                Path(run_config["split"]).resolve() == split_path and
                run_config.get("csv_sha256") == digest(csv_path) and
                run_config.get("split_sha256") == digest(split_path) and
                metric.get("split_sha256") == digest(split_path),
                f"{row['run_key']}: input paths/hashes differ")
        require(metric.get("outer_test_used_for_selection") is False,
                f"{row['run_key']}: missing explicit no-test-selection flag")
        require(bool(run_config.get("wandb_run_url")), f"{row['run_key']}: W&B URL absent")
        for name in ("best_checkpoint", "resume_checkpoint"):
            path = Path(metric[name])
            require(path.is_file() and path.stat().st_size > 0, f"{row['run_key']}: absent/empty {name}")
        for name in ("epochs_completed", "optimizer_updates", "trainable_parameters",
                     "runtime_seconds", "max_gpu_memory_allocated_bytes", "best_inner_validation_mae"):
            value = metric.get(name)
            require(isinstance(value, (float, int)) and np.isfinite(value) and value >= 0,
                    f"{row['run_key']}: invalid {name}")
        require(50 <= metric["epochs_completed"] <= 200 and metric["optimizer_updates"] > 0 and
                metric["trainable_parameters"] > 0 and metric["runtime_seconds"] > 0 and
                metric["max_gpu_memory_allocated_bytes"] > 0,
                f"{row['run_key']}: incomplete training/cost record")

        prediction = pd.read_csv(directory / "outer_test_predictions.csv")
        required = {"protocol", "backbone", "scheme", "mode", "task", "fold", "seed", "row_id", "inchi", "y_true", "y_pred"}
        require(required <= set(prediction) and len(prediction) > 0 and
                not prediction[list(required)].isna().any().any(), f"{row['run_key']}: incomplete prediction fields")
        for name in ("protocol", "scheme", "backbone", "mode", "fold", "seed"):
            require((prediction[name] == expected_identity[name]).all(), f"{row['run_key']}: prediction {name} mismatch")
        require(set(prediction["task"]) == set(tasks), f"{row['run_key']}: prediction endpoint set mismatch")
        numeric = prediction[["fold", "seed", "row_id", "y_true", "y_pred"]].to_numpy(dtype=float)
        require(np.isfinite(numeric).all() and
                np.array_equal(numeric[:, :3], np.floor(numeric[:, :3])), f"{row['run_key']}: nonfinite or nonintegral numeric fields")
        require(not prediction.duplicated(["task", "inchi"]).any() and
                not prediction.duplicated(["task", "row_id"]).any(), f"{row['run_key']}: duplicate compound-endpoint rows")
        require(set(metric.get("outer_test_endpoint_mae", {})) == set(tasks), f"{row['run_key']}: metric endpoint set mismatch")
        for current_task in tasks:
            observed = prediction.loc[prediction["task"] == current_task].set_index("inchi")
            if mode == "mtl":
                selected = combined.iloc[scheme_parts[scheme][fold]["outer_test"]]
                selected = selected.loc[selected[current_task] == 1]
                expected_truth = selected.set_index("inchi")[f"{current_task}_value"]
                expected_ids = pd.Series(selected.index.to_numpy(), index=selected["inchi"])
            else:
                selected = endpoint_frames[task].iloc[endpoint_parts[(scheme, task)][fold]["outer_test"]]
                expected_truth = selected.set_index("inchi")["ri"]
                expected_ids = pd.Series(selected.index.to_numpy(), index=selected["inchi"])
            require(set(observed.index) == set(expected_truth.index), f"{row['run_key']}/{current_task}: missing/extra test molecules")
            expected_values = expected_truth.loc[observed.index].to_numpy(dtype=np.float32).astype(float)
            require(np.allclose(observed["y_true"].to_numpy(dtype=float), expected_values, rtol=0, atol=1e-6),
                    f"{row['run_key']}/{current_task}: test targets differ from source tensors")
            require(np.array_equal(observed["row_id"].to_numpy(dtype=int), expected_ids.loc[observed.index].to_numpy(dtype=int)),
                    f"{row['run_key']}/{current_task}: row-ID/InChI mapping differs from source")
            recomputed = float(np.abs(observed["y_true"] - observed["y_pred"]).mean())
            recorded = float(metric["outer_test_endpoint_mae"][current_task])
            require(np.isfinite(recorded) and np.isclose(recorded, recomputed, rtol=0, atol=1e-6),
                    f"{row['run_key']}/{current_task}: saved MAE does not reproduce")
            run_rows.append({"run_key": row["run_key"], "task": current_task,
                             "observations": len(observed), "recomputed_mae": recomputed})
        all_predictions.append(prediction[[*IDENTITY_FIELDS, "inchi", "y_true", "y_pred"]])

    for name, expected in expected_files.items():
        actual = {path.resolve() for path in root.glob(f"*/*/*/*/fold_*/seed_*/{name}")}
        require(actual == expected, f"Missing/extra {name} run artifacts: {len(actual)} found, 180 expected")
    predictions = pd.concat(all_predictions, ignore_index=True)
    oof_keys = ["scheme", "backbone", "mode", "task", "inchi"]
    require(not predictions.duplicated(oof_keys).any(), "Repeated compound-endpoint OOF identity across folds")
    pair_keys = ["scheme", "backbone", "task", "fold", "inchi"]
    stl = predictions.loc[predictions["mode"] == "stl"]
    mtl = predictions.loc[predictions["mode"] == "mtl"]
    paired = stl.merge(mtl, on=pair_keys, how="outer", validate="one_to_one", indicator=True,
                       suffixes=("_stl", "_mtl"))
    require((paired["_merge"] == "both").all() and len(paired) == len(stl) == len(mtl),
            "STL and MTL OOF identities do not pair exactly")
    require(np.allclose(paired["y_true_stl"], paired["y_true_mtl"], rtol=0, atol=1e-6),
            "Paired STL/MTL targets differ")
    # Also verify identical test labels and identities between the two backbones.
    cross_keys = ["scheme", "mode", "task", "fold", "inchi"]
    cross = predictions.loc[predictions["backbone"] == "pagtn"].merge(
        predictions.loc[predictions["backbone"] == "deepgcn"], on=cross_keys,
        how="outer", validate="one_to_one", indicator=True, suffixes=("_pagtn", "_deepgcn"))
    require((cross["_merge"] == "both").all() and
            np.allclose(cross["y_true_pagtn"], cross["y_true_deepgcn"], rtol=0, atol=1e-6),
            "Backbones do not evaluate identical compound-endpoint targets")
    coverage = predictions.groupby(["scheme", "backbone", "mode", "task"]).size()
    for (scheme, backbone, mode, task), count in coverage.items():
        require(count == int(combined[task].sum()), f"{scheme}/{backbone}/{mode}/{task}: incomplete full OOF coverage")
    require(len(coverage) == 64, "Missing scheme/backbone/mode/task coverage group")
    return {
        "status": "PASS", "protocol": PROTOCOL_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "validated_runs": 180, "prediction_rows": len(predictions), "paired_rows": len(paired),
        "run_endpoint_metric_checks": len(run_rows), "coverage_groups": len(coverage),
        "fixed_config_sha256": fixed_hash, "run_manifest_sha256": digest(args.run_manifest.resolve()),
        "dataset_sha256": DATASET_SHA256,
        "combined_split_sha256": {scheme: digest(path) for scheme, path in scheme_splits.items()},
        "unique_input_hashes_checked": len(hashes),
        "target_comparison": "Source CSV values converted to float32; absolute tolerance 1e-6",
        "metric_comparison": "Recomputed saved endpoint MAE; absolute tolerance 1e-6",
        "warnings": source_warnings(),
        "run_endpoint_metrics": run_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("pagtn-root", "run-root", "run-manifest", "fixed-config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    destination = args.output.resolve()
    try:
        report = audit(args)
    except Exception as exc:
        report = {"status": "FAIL", "protocol": PROTOCOL_TAG,
                  "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                  "error": f"{type(exc).__name__}: {exc}"}
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        raise
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "run_endpoint_metrics"}, indent=2))


if __name__ == "__main__":
    main()
