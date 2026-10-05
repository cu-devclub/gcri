#!/usr/bin/env python
"""Read-only CPU preflight for corrected PAGTN LOTO outer-test CV."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch

from leave_one_out_model import PAGTNLeaveOneTaskOut
from main_8task_outer_test_cv import sha256_file, validate_split
from model import masked_weighted_mse_loss
from protocol import (
    BATCH_SIZE, DATASET_SHA256, DISPLAY_ORDER, EXPECTED_SELECTED_PARAMS,
    EXPECTED_SELECTED_TRIAL, FROZEN_CONFIG_SCHEMA, FROZEN_MANIFEST_SHA256,
    FULL_REFERENCE_PROTOCOL, MAX_EPOCHS, MIN_DELTA, MIN_EPOCHS, PATIENCE,
    PROTOCOL, REFERENCE_DATAMODULE_SHA256, REFERENCE_MODEL_SHA256,
    REFERENCE_TRAINER_SHA256, SPLIT_SCHEMA, SPLIT_SHA256, TASK_ORDER,
    TASK_WEIGHTS, active_weights,
)


def main() -> None:
    root = Path.cwd()
    csv_path = root / "data/multi_task_8RI_NIST_midpolar_full.csv"
    split_path = root / "data/splits/outer_test_cv_v1/mtl8_outer_test_k5_seed72.json"
    manifest_path = root / "outputs/pagtn_first30_complete_frozen_manifest.json"
    trainer_path = root / "src/multi_task/main_8task_outer_test_cv.py"
    model_path = root / "src/multi_task/model.py"
    datamodule_path = root / "src/multi_task/datamodule.py"
    feature_root = root / "data/featurized/multi_task_8RI_NIST_midpolar_full"
    full_root = root / "outputs/mtl8_outer_test_cv_first30_v2"
    required = (
        csv_path, split_path, manifest_path, trainer_path, model_path,
        datamodule_path, feature_root, full_root,
    )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required reference artifacts are missing: {missing}")

    split = json.loads(split_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = manifest.get("mtl", {})
    checks = {
        "dataset_hash_matches": sha256_file(csv_path) == DATASET_SHA256,
        "strict_split_hash_matches": sha256_file(split_path) == SPLIT_SHA256,
        "frozen_manifest_hash_matches": sha256_file(manifest_path) == FROZEN_MANIFEST_SHA256,
        "reference_trainer_hash_matches": sha256_file(trainer_path) == REFERENCE_TRAINER_SHA256,
        "reference_model_hash_matches": sha256_file(model_path) == REFERENCE_MODEL_SHA256,
        "reference_datamodule_hash_matches": sha256_file(datamodule_path) == REFERENCE_DATAMODULE_SHA256,
        "split_schema_matches": split.get("schema") == SPLIT_SCHEMA,
        "split_task_tensor_order_matches": split.get("task_order") == list(TASK_ORDER),
        "split_has_five_folds": split.get("n_splits") == 5 and len(split.get("folds", [])) == 5,
        "frozen_manifest_schema_matches": manifest.get("schema") == FROZEN_CONFIG_SCHEMA,
        "frozen_selection_has_30_complete_trials": (
            manifest.get("selection_complete_trial_count") == 30
            and selected.get("selection_complete_trial_count") == 30
        ),
        "frozen_params_match_corrected_full_model": selected.get("selected_params") == EXPECTED_SELECTED_PARAMS,
        "frozen_trial_matches": selected.get("selected_trial") == EXPECTED_SELECTED_TRIAL,
        "fixed_training_limits_match": (
            BATCH_SIZE, MAX_EPOCHS, MIN_EPOCHS, PATIENCE, MIN_DELTA
        ) == (32, 200, 50, 30, 0.001),
        "display_order_is_name_mapped": set(DISPLAY_ORDER) == set(TASK_ORDER),
        "featurized_cache_has_45718_graphs": len(list(feature_root.glob("*.pt"))) == 45_718,
    }

    all_inner_train, all_inner_val, all_outer = [], [], []
    for fold in range(5):
        _, fold_payload = validate_split(csv_path, split_path, fold)
        train_ids = set(map(int, fold_payload["inner_train_row_ids"]))
        val_ids = set(map(int, fold_payload["inner_val_row_ids"]))
        outer_ids = set(map(int, fold_payload["outer_test_row_ids"]))
        checks[f"fold{fold}_three_way_disjoint"] = not (
            train_ids & val_ids or train_ids & outer_ids or val_ids & outer_ids
        )
        checks[f"fold{fold}_three_way_complete"] = len(train_ids | val_ids | outer_ids) == 45_718
        checks[f"fold{fold}_all_endpoints_in_inner_validation"] = set(
            fold_payload["inner_val_label_counts"]
        ) == set(TASK_ORDER) and all(fold_payload["inner_val_label_counts"].values())
        all_inner_train.append(train_ids)
        all_inner_val.append(val_ids)
        all_outer.append(outer_ids)
    checks["outer_folds_partition_all_molecules_once"] = (
        len(set.union(*all_outer)) == 45_718
        and sum(map(len, all_outer)) == 45_718
    )

    full_frames = []
    for fold in range(5):
        directory = full_root / f"fold{fold}"
        metrics_path = directory / "outer_test_metrics.json"
        prediction_path = directory / "outer_test_predictions_labeled.csv"
        if not metrics_path.is_file() or not prediction_path.is_file():
            checks[f"corrected_full_fold{fold}_complete"] = False
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        frame = pd.read_csv(prediction_path)
        checks[f"corrected_full_fold{fold}_valid"] = (
            metrics.get("protocol") == FULL_REFERENCE_PROTOCOL
            and metrics.get("fold") == fold
            and metrics.get("dataset_sha256") == DATASET_SHA256
            and metrics.get("split_sha256") == SPLIT_SHA256
            and metrics.get("outer_test_used_for_model_selection") is False
            and len(frame) == sum(split["folds"][fold]["outer_test_label_counts"].values())
            and set(frame["partition"]) == {"outer_test"}
            and (frame["fold"].astype(int) == fold).all()
            and (frame["mask"].astype(int) == 1).all()
        )
        full_frames.append(frame)
    if len(full_frames) == 5:
        full = pd.concat(full_frames, ignore_index=True)
        checks["corrected_full_reference_has_56952_labels"] = len(full) == 56_952
        checks["corrected_full_reference_identity_unique"] = not full.duplicated(["task", "row_id"]).any()

    prediction = torch.tensor([[2.0, 5.0]], requires_grad=True)
    target = torch.tensor([[1.0, 1.0]])
    mask = torch.ones_like(prediction)
    loss = masked_weighted_mse_loss(prediction, target, mask, torch.tensor([1.0, 0.0]))
    loss.backward()
    checks["zero_weight_excludes_loss"] = abs(float(loss) - 1.0) < 1e-8
    checks["zero_weight_excludes_gradient"] = float(prediction.grad[0, 1]) == 0.0
    checks["each_ablation_zeros_exactly_one_endpoint"] = all(
        sum(value == 0 for value in active_weights(task)) == 1
        and active_weights(task)[TASK_ORDER.index(task)] == 0
        and all(
            active_weights(task)[index] == TASK_WEIGHTS[index]
            for index in range(8) if index != TASK_ORDER.index(task)
        )
        for task in TASK_ORDER
    )
    test_model = PAGTNLeaveOneTaskOut(
        omitted_task="MP-VAN",
        learning_rate=0.0003,
        dropout=0.1,
        num_layers=3,
        num_heads=4,
        hidden_features=64,
        output_node_features=64,
        gamma=0.3,
        step_size=70,
        task_weights=active_weights("MP-VAN"),
        log_train_task_metrics=False,
    )
    checks["ablation_model_constructs"] = (
        test_model.omitted_task == "MP-VAN"
        and test_model.omitted_task_idx == TASK_ORDER.index("MP-VAN")
        and float(test_model.task_weights[test_model.omitted_task_idx]) == 0.0
    )

    checks = {key: bool(value) for key, value in checks.items()}
    payload = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "protocol": PROTOCOL,
        "analysis": "PAGTN eight-endpoint leave-one-source-endpoint-out transfer analysis",
        "dataset_sha256": sha256_file(csv_path),
        "split_sha256": sha256_file(split_path),
        "frozen_config_manifest_sha256": sha256_file(manifest_path),
        "task_tensor_order": list(TASK_ORDER),
        "task_display_order": list(DISPLAY_ORDER),
        "selected_hyperparameters": EXPECTED_SELECTED_PARAMS,
        "base_task_weights": list(TASK_WEIGHTS),
        "checkpoint_selection": "macro inner-validation MAE over seven retained endpoints",
        "terminal_evaluation": "untouched outer-test fold",
        "comparison_note": (
            "The corrected full model uses its eight-endpoint macro-selected checkpoint; "
            "each LOTO model uses the analogous macro over seven retained endpoints. "
            "The matrix therefore measures the marginal effect of task omission on the "
            "complete training-and-selection pipeline, not an isolated causal pairwise effect."
        ),
        "checks": checks,
        "pending_gpu_gates": ["online-W&B disposable smoke", "exactly one real one-GPU canary"],
        "preflight_corrections": [
            "Normalized pandas/numpy Boolean check values before JSON serialization; "
            "the first read-only audit attempt created no training outputs."
        ],
    }
    destination = root / "outputs/task_transfer_outer_cv_v2/preflight/protocol_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if payload["status"] != "PASS":
        raise RuntimeError("Corrected LOTO CPU preflight failed")


if __name__ == "__main__":
    main()
