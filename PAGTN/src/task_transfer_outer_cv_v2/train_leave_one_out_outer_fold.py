#!/usr/bin/env python
"""Train one corrected outer-test PAGTN leave-one-task-out fold."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
import torch
import wandb
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger

from datamodule import PagtnDataModuleMTL
from main_8task_outer_test_cv import prediction_frame, sha256_file, validate_split
from leave_one_out_model import PAGTNLeaveOneTaskOut
from protocol import (
    BATCH_SIZE, DATASET_SHA256, EXPECTED_SELECTED_PARAMS,
    EXPECTED_SELECTED_TRIAL, EXPECTED_SELECTED_VALUE, FROZEN_CONFIG_SCHEMA,
    FROZEN_MANIFEST_SHA256, MAX_EPOCHS, MIN_DELTA, MIN_EPOCHS, NUM_WORKERS,
    PATIENCE, PROTOCOL, SEED, SPLIT_SCHEMA, SPLIT_SHA256, TASK_ORDER,
    REFERENCE_DATAMODULE_SHA256, REFERENCE_MODEL_SHA256,
    REFERENCE_TRAINER_SHA256, active_weights,
)


def atomic_json(payload: dict, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def retained_outer_metrics(frame: pd.DataFrame, omitted_task: str) -> dict:
    labeled = frame.loc[(frame["mask"] == 1) & (frame["task"] != omitted_task)].copy()
    tasks = {}
    for task in TASK_ORDER:
        if task == omitted_task:
            continue
        subset = labeled.loc[labeled["task"] == task]
        if subset.empty:
            raise RuntimeError(f"Outer test has no observed labels for retained endpoint {task}")
        tasks[task] = {"n": int(len(subset)), "mae": float(subset["absolute_error"].mean())}
    return {
        "omitted_task_not_evaluated": omitted_task,
        "macro_mae_retained": float(sum(item["mae"] for item in tasks.values()) / len(tasks)),
        "tasks": tasks,
    }


def completion_is_valid(output: Path, omitted_task: str, fold: int) -> bool:
    required = (
        output / "COMPLETE.json",
        output / "config.json",
        output / "outer_test_metrics.json",
        output / "outer_test_predictions_labeled.csv",
        output / "outer_test_predictions_all_tasks.csv",
    )
    if not all(path.is_file() and path.stat().st_size > 0 for path in required):
        return False
    try:
        marker = json.loads(required[0].read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        marker.get("status") == "COMPLETE"
        and marker.get("protocol") == PROTOCOL
        and marker.get("omitted_task") == omitted_task
        and marker.get("fold") == fold
        and marker.get("dataset_sha256") == DATASET_SHA256
        and marker.get("split_sha256") == SPLIT_SHA256
        and marker.get("outer_test_used_for_model_selection") is False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--omitted-task", choices=TASK_ORDER, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--csv", type=Path, default=Path("data/multi_task_8RI_NIST_midpolar_full.csv"))
    parser.add_argument(
        "--featurized-dir", type=Path,
        default=Path("data/featurized/multi_task_8RI_NIST_midpolar_full"),
    )
    parser.add_argument(
        "--split", type=Path,
        default=Path("data/splits/outer_test_cv_v1/mtl8_outer_test_k5_seed72.json"),
    )
    parser.add_argument(
        "--frozen-config-manifest", type=Path,
        default=Path("outputs/pagtn_first30_complete_frozen_manifest.json"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("outputs/task_transfer_outer_cv_v2"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/task_transfer_outer_cv_v2"))
    parser.add_argument("--local-log-root", type=Path, default=Path("outputs/task_transfer_outer_cv_v2_logs"))
    parser.add_argument("--wandb-project", default="GCRI-PAGTN-Task-Transfer-OuterTest-CV-V2")
    parser.add_argument("--wandb-group", default="PAGTN-MTL8-LOTO-OuterTest-CV-V2")
    parser.add_argument("--run-suffix", default="v2")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--min-epochs", type=int, default=MIN_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--min-delta", type=float, default=MIN_DELTA)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if os.environ.get("WANDB_MODE", "online").lower() != "online":
        raise RuntimeError("LOTO runs require online W&B tracking")
    frozen_training = (
        args.seed, args.batch_size, args.max_epochs, args.min_epochs,
        args.patience, args.min_delta,
    )
    expected_training = (SEED, BATCH_SIZE, MAX_EPOCHS, MIN_EPOCHS, PATIENCE, MIN_DELTA)
    if not args.smoke_test and frozen_training != expected_training:
        raise ValueError("The frozen LOTO training protocol was changed")

    csv_path = args.csv.resolve()
    split_path = args.split.resolve()
    manifest_path = args.frozen_config_manifest.resolve()
    for path in (csv_path, split_path, manifest_path, args.featurized_dir.resolve()):
        if not path.exists():
            raise FileNotFoundError(path)
    split, fold_payload = validate_split(csv_path, split_path, args.fold)
    if split.get("schema") != SPLIT_SCHEMA:
        raise ValueError("Strict split schema mismatch")
    identities = {
        "dataset_sha256": sha256_file(csv_path),
        "split_sha256": sha256_file(split_path),
        "frozen_config_manifest_sha256": sha256_file(manifest_path),
    }
    expected_identities = {
        "dataset_sha256": DATASET_SHA256,
        "split_sha256": SPLIT_SHA256,
        "frozen_config_manifest_sha256": FROZEN_MANIFEST_SHA256,
    }
    if identities != expected_identities:
        raise RuntimeError(f"Input provenance mismatch: {identities}")

    source_root = Path(__file__).resolve().parents[1]
    reference_sources = {
        "main_8task_outer_test_cv.py": (
            source_root / "multi_task/main_8task_outer_test_cv.py",
            REFERENCE_TRAINER_SHA256,
        ),
        "model.py": (source_root / "multi_task/model.py", REFERENCE_MODEL_SHA256),
        "datamodule.py": (
            source_root / "multi_task/datamodule.py",
            REFERENCE_DATAMODULE_SHA256,
        ),
    }
    for name, (path, expected_hash) in reference_sources.items():
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise RuntimeError(f"Reference source identity mismatch: {name}")
    implementation_hashes = {
        "train_leave_one_out_outer_fold.py": sha256_file(Path(__file__).resolve()),
        "leave_one_out_model.py": sha256_file(Path(__file__).resolve().with_name("leave_one_out_model.py")),
        "protocol.py": sha256_file(Path(__file__).resolve().with_name("protocol.py")),
        **{name: expected_hash for name, (_, expected_hash) in reference_sources.items()},
    }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = manifest.get("mtl", {})
    if manifest.get("schema") != FROZEN_CONFIG_SCHEMA:
        raise ValueError("Frozen configuration schema mismatch")
    if manifest.get("selection_complete_trial_count") != 30:
        raise ValueError("Frozen configuration was not selected from 30 COMPLETE trials")
    if selected.get("selection_complete_trial_count") != 30:
        raise ValueError("MTL selection window was not 30 COMPLETE trials")
    if selected.get("selected_params") != EXPECTED_SELECTED_PARAMS:
        raise ValueError("Frozen MTL hyperparameters differ from the corrected full model")
    if selected.get("selected_trial") != EXPECTED_SELECTED_TRIAL:
        raise ValueError("Frozen selected trial differs from protocol")
    if abs(float(selected.get("selected_value")) - EXPECTED_SELECTED_VALUE) > 1e-12:
        raise ValueError("Frozen selected objective differs from protocol")

    output = args.output_root.resolve() / f"minus_{args.omitted_task}" / f"fold{args.fold}"
    checkpoint_dir = args.checkpoint_root.resolve() / f"minus_{args.omitted_task}" / f"fold{args.fold}"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if completion_is_valid(output, args.omitted_task, args.fold):
        print(f"Already complete and provenance-validated: {output}")
        return

    seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("medium")
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    data_module = PagtnDataModuleMTL(
        csv_path=None,
        batch_size=args.batch_size,
        stratify=False,
        random_state=args.seed,
        num_workers=args.num_workers,
        featurizer_kwargs={"max_length": 5},
        use_featurized=True,
        featurized_dir=str(args.featurized_dir.resolve()),
        split_cache_path=str(split_path),
        fold_idx=args.fold,
        include_metadata=True,
        task_order=TASK_ORDER,
    )
    data_module.setup("fit")
    if data_module.test_dataset is None:
        raise RuntimeError("Strict outer-test partition was not loaded")

    weights = active_weights(args.omitted_task)
    params = EXPECTED_SELECTED_PARAMS
    model = PAGTNLeaveOneTaskOut(
        omitted_task=args.omitted_task,
        learning_rate=params["learning_rate"],
        dropout=params["dropout"],
        num_layers=params["num_layers"],
        num_heads=4,
        hidden_features=params["hidden_features"],
        output_node_features=params["hidden_features"],
        gamma=params["gamma"],
        step_size=params["step_size"],
        task_weights=weights,
        log_train_task_metrics=False,
    )

    config = {
        "protocol": PROTOCOL,
        "split_schema": SPLIT_SCHEMA,
        "omitted_task": args.omitted_task,
        "omitted_task_index": TASK_ORDER.index(args.omitted_task),
        "fold": args.fold,
        "task_tensor_order": list(TASK_ORDER),
        "active_task_weights": list(weights),
        "selected_optuna_study": selected["study_name"],
        "selected_optuna_trial": selected["selected_trial"],
        "selected_optuna_value": selected["selected_value"],
        "selected_hyperparameters": params,
        "hyperparameter_status": "frozen_best_of_earliest_30_complete_trials",
        "checkpoint_selection": "unweighted macro inner-validation MAE over seven retained endpoints",
        "outer_test_role": "terminal evaluation only after checkpoint selection",
        "outer_test_used_for_model_selection": False,
        "training_objective_change": "omitted source endpoint has zero training-loss weight",
        "seed": args.seed,
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "max_epochs": args.max_epochs,
        "min_epochs": args.min_epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "smoke_test": args.smoke_test,
        "inner_train_rows": len(fold_payload["inner_train_row_ids"]),
        "inner_validation_rows": len(fold_payload["inner_val_row_ids"]),
        "outer_test_rows": len(fold_payload["outer_test_row_ids"]),
        "inner_train_label_counts": fold_payload["inner_train_label_counts"],
        "inner_validation_label_counts": fold_payload["inner_val_label_counts"],
        "outer_test_label_counts": fold_payload["outer_test_label_counts"],
        "implementation_sha256": implementation_hashes,
        **identities,
    }

    checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        monitor="val_mae_avg_active",
        mode="min",
        save_top_k=1,
        save_last=True,
        save_weights_only=False,
        filename=(
            f"minus-{args.omitted_task}-outer-fold{args.fold}"
            + "-{epoch:03d}-{val_mae_avg_active:.4f}"
        ),
    )
    early_stop = EarlyStopping(
        monitor="val_mae_avg_active",
        mode="min",
        patience=args.patience,
        min_delta=args.min_delta,
    )

    run_id = (
        f"pagtn-loto-outer-v2-minus-{args.omitted_task}-fold{args.fold}"
        f"-seed{args.seed}-{args.run_suffix}"
    )
    try:
        run = wandb.init(
            project=args.wandb_project,
            name=run_id,
            id=run_id,
            resume="allow",
            group=args.wandb_group,
            reinit=True,
            settings=wandb.Settings(init_timeout=300),
            config=config,
            tags=["PAGTN", "MTL", "LOTO", "outer-test-cv-v2", args.omitted_task],
        )
    except Exception as error:
        raise RuntimeError("Online W&B initialization failed") from error
    if run is None or run.settings.mode != "online":
        if run is not None:
            run.finish(exit_code=1)
        raise RuntimeError("W&B did not initialize in online mode")
    config.update({"wandb_project": args.wandb_project, "wandb_run_id": run.id, "wandb_run_url": run.url})
    atomic_json(config, output / "config.json")

    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=args.max_epochs,
        min_epochs=args.min_epochs,
        logger=[
            WandbLogger(experiment=run, log_model=False),
            CSVLogger(save_dir=str(args.local_log_root.resolve()), name=f"minus_{args.omitted_task}_fold{args.fold}"),
        ],
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="epoch"), early_stop],
        log_every_n_steps=500,
        enable_progress_bar=False,
        enable_model_summary=False,
        # The metric guard requires all seven retained endpoints. Lightning's
        # default two-batch sanity pass is intentionally partial and can omit
        # sparse endpoints even when the complete inner-validation partition
        # contains them, so validation begins with the first full epoch pass.
        num_sanity_val_steps=0,
        deterministic=False,
        default_root_dir=str(output),
    )

    started = time.time()
    try:
        last_checkpoint = checkpoint_dir / "last.ckpt"
        trainer.fit(
            model,
            datamodule=data_module,
            ckpt_path=str(last_checkpoint) if last_checkpoint.is_file() else None,
        )
        if not checkpoint.best_model_path or checkpoint.best_model_score is None:
            raise RuntimeError("Training completed without an inner-validation checkpoint")

        inner_rows = trainer.validate(
            model,
            dataloaders=data_module.val_dataloader(),
            ckpt_path=checkpoint.best_model_path,
            verbose=True,
        )
        inner_metrics = {key: float(value) for key, value in inner_rows[0].items()}
        atomic_json(inner_metrics, output / "inner_validation_metrics.json")

        batches = trainer.predict(
            model,
            dataloaders=data_module.test_dataloader(),
            ckpt_path=checkpoint.best_model_path,
            return_predictions=True,
        )
        frame = prediction_frame(batches, args.fold)
        frame.to_csv(output / "outer_test_predictions_all_tasks.csv", index=False)
        labeled = frame.loc[frame["mask"] == 1].copy()
        labeled.to_csv(output / "outer_test_predictions_labeled.csv", index=False)
        metrics = retained_outer_metrics(frame, args.omitted_task)
        metrics_payload = {
            **config,
            "best_checkpoint": checkpoint.best_model_path,
            "best_inner_validation_macro_active_mae": float(checkpoint.best_model_score.detach().cpu()),
            "inner_validation_metrics": inner_metrics,
            "outer_test": metrics,
            "outer_test_used_for_model_selection": False,
            "training_seconds_this_process": time.time() - started,
            "max_gpu_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        }
        atomic_json(metrics_payload, output / "outer_test_metrics.json")
        run.log({"outer_test/macro_mae_retained": metrics["macro_mae_retained"]})
        for task, values in metrics["tasks"].items():
            run.log({f"outer_test/mae/{task}": values["mae"]})

        complete = {
            "status": "COMPLETE",
            "protocol": PROTOCOL,
            "omitted_task": args.omitted_task,
            "fold": args.fold,
            "dataset_sha256": identities["dataset_sha256"],
            "split_sha256": identities["split_sha256"],
            "frozen_config_manifest_sha256": identities["frozen_config_manifest_sha256"],
            "best_checkpoint": checkpoint.best_model_path,
            "best_inner_validation_macro_active_mae": metrics_payload["best_inner_validation_macro_active_mae"],
            "outer_test_macro_mae_retained": metrics["macro_mae_retained"],
            "outer_test_used_for_model_selection": False,
            "max_gpu_memory_allocated_bytes": metrics_payload["max_gpu_memory_allocated_bytes"],
            "wandb_run_id": run.id,
            "completed_at_unix": time.time(),
        }
        atomic_json(complete, output / "COMPLETE.json")
        run.summary.update(complete)
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
