#!/usr/bin/env python
"""Train one PAGTN-STL endpoint/fold with an untouched outer test set."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import wandb
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger

from single_task_datamodule_8task import PagtnSingleTaskDataModule, sha256_file
from single_task_model_8task import PAGTNSingleTaskLightning


TASK_ORDER = (
    "SP-KV",
    "NP-KV",
    "P-KV",
    "SP-VAN",
    "NP-VAN",
    "P-VAN",
    "MP-KV",
    "MP-VAN",
)
SPLIT_SCHEMA = "gcri_pagtn_outer_test_cv_v1"
FROZEN_CONFIG_SCHEMA = "gcri_pagtn_first30_complete_frozen_v1"
TRAINING_PROTOCOL = "gcri_pagtn_outer_test_cv_first30_v2"


def metadata_values(batch, key, n):
    value = batch.get(key)
    if value is None:
        return [None] * n
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    elif isinstance(value, tuple):
        value = list(value)
    elif not isinstance(value, list):
        value = [value] * n
    if len(value) != n:
        raise ValueError(f"Metadata {key} has length {len(value)}, expected {n}")
    return value


def validate_split(csv_path: Path, split_path: Path, task: str, fold_idx: int):
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split.get("schema") != SPLIT_SCHEMA:
        raise ValueError(f"Expected split schema {SPLIT_SCHEMA!r}")
    if split.get("task") != task:
        raise ValueError("Split task identity mismatch")
    if split.get("single_task_csv_sha256") != sha256_file(csv_path):
        raise ValueError("Single-task CSV SHA-256 differs from the split manifest")
    if split.get("n_splits") != 5 or len(split.get("folds", [])) != 5:
        raise ValueError("Expected five complete outer folds")
    fold = split["folds"][fold_idx]
    partitions = [
        set(map(int, fold["inner_train_row_ids"])),
        set(map(int, fold["inner_val_row_ids"])),
        set(map(int, fold["outer_test_row_ids"])),
    ]
    if partitions[0] & partitions[1] or partitions[0] & partitions[2] or partitions[1] & partitions[2]:
        raise ValueError("Inner-train, inner-validation, and outer-test IDs overlap")
    if len(set.union(*partitions)) != split.get("total_rows"):
        raise ValueError("Three-way fold does not cover every endpoint row")
    return split, fold


def prediction_frame(batches, task: str, fold_idx: int) -> pd.DataFrame:
    rows = []
    for batch in batches:
        truth = batch["y_true"].detach().cpu().numpy()
        prediction = batch["y_pred"].detach().cpu().numpy()
        n = len(truth)
        metadata = {
            key: metadata_values(batch, key, n)
            for key in ("row_id", "inchi", "compound_name", "smiles", "group")
        }
        for index in range(n):
            rows.append(
                {
                    "task": task,
                    "fold": fold_idx,
                    "partition": "outer_test",
                    "row_id": int(metadata["row_id"][index]),
                    "inchi": metadata["inchi"][index],
                    "compound_name": metadata["compound_name"][index],
                    "smiles": metadata["smiles"][index],
                    "group": metadata["group"][index],
                    "y_true": float(truth[index]),
                    "y_pred": float(prediction[index]),
                    "absolute_error": float(abs(truth[index] - prediction[index])),
                }
            )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASK_ORDER)
    parser.add_argument("--fold-idx", type=int, required=True, choices=range(5))
    parser.add_argument("--csv", required=True)
    parser.add_argument("--featurized-dir", required=True)
    parser.add_argument("--split-cache", required=True)
    parser.add_argument(
        "--frozen-config-manifest",
        default="outputs/pagtn_first30_complete_frozen_manifest.json",
    )
    parser.add_argument(
        "--output-root", default="outputs/stl8_outer_test_cv_first30_v2"
    )
    parser.add_argument(
        "--checkpoint-root", default="checkpoints/stl8_outer_test_cv_first30_v2"
    )
    parser.add_argument(
        "--local-log-root", default="outputs/stl8_outer_test_cv_first30_v2_logs"
    )
    parser.add_argument(
        "--wandb-project", default="GCRI-PAGTN-STL-OuterTest-CV-First30-V2"
    )
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=0.001)
    args = parser.parse_args()

    csv_path = Path(args.csv)
    split_path = Path(args.split_cache)
    manifest_path = Path(args.frozen_config_manifest)
    for path in (csv_path, split_path, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    split, fold = validate_split(csv_path, split_path, args.task, args.fold_idx)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != FROZEN_CONFIG_SCHEMA:
        raise ValueError("PAGTN frozen-configuration manifest schema mismatch")
    if manifest.get("task_order") != list(TASK_ORDER):
        raise ValueError("Frozen Optuna manifest task order mismatch")
    if manifest.get("selection_complete_trial_count") != 30:
        raise ValueError("PAGTN configuration was not frozen from 30 COMPLETE trials")
    selected = manifest.get("stl", {}).get(args.task)
    if selected is None or selected.get("selection_complete_trial_count") != 30:
        raise ValueError(f"{args.task}: missing 30-COMPLETE-trial frozen selection")
    params = selected["selected_params"]
    expected_params = {
        "num_layers",
        "hidden_features",
        "dropout",
        "learning_rate",
        "step_size",
        "gamma",
    }
    if set(params) != expected_params:
        raise ValueError(f"Unexpected frozen hyperparameters: {params}")

    output_dir = Path(args.output_root) / args.task / f"fold{args.fold_idx}"
    checkpoint_dir = Path(args.checkpoint_root) / args.task / f"fold{args.fold_idx}"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "outer_test_metrics.json"
    predictions_path = output_dir / "outer_test_predictions.csv"
    if metrics_path.is_file() and predictions_path.is_file():
        print(f"{args.task} fold {args.fold_idx} is complete; preserving outputs")
        return

    seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("medium")
    data_module = PagtnSingleTaskDataModule(
        csv_path=csv_path,
        featurized_dir=args.featurized_dir,
        split_cache_path=split_path,
        task=args.task,
        fold_idx=args.fold_idx,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=False,
        include_metadata=True,
    )
    data_module.setup("fit")
    if data_module.test_dataset is None:
        raise RuntimeError("Strict outer-test split was not loaded")

    model = PAGTNSingleTaskLightning(
        **params,
        num_heads=4,
        output_node_features=params["hidden_features"],
    )
    checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        monitor="val_mae",
        mode="min",
        save_top_k=1,
        save_last=True,
        save_weights_only=False,
        filename=f"{args.task}-outer-fold{args.fold_idx}" + "-{epoch:03d}-{val_mae:.4f}",
    )

    run_id = (
        f"pagtn-stl8-{args.task.lower()}-outer-test-first30-v2-"
        f"fold{args.fold_idx}-seed{args.seed}"
    )
    run = wandb.init(
        project=args.wandb_project,
        name=run_id,
        id=run_id,
        resume="allow",
        group=f"PAGTN-STL8-{args.task}-OuterTest-CV-First30-V2-seed72",
        reinit=True,
        settings=wandb.Settings(init_timeout=300),
        config={
            "protocol": TRAINING_PROTOCOL,
            "split_schema": SPLIT_SCHEMA,
            "task": args.task,
            "fold": args.fold_idx,
            "seed": args.seed,
            "selected_optuna_study": selected["study_name"],
            "selected_optuna_trial": selected["selected_trial"],
            "selected_optuna_value": selected["selected_value"],
            "selected_hyperparameters": params,
            "hyperparameter_status": "frozen_best_of_earliest_30_complete_trials",
            "frozen_config_manifest_sha256": sha256_file(manifest_path),
            "dataset_sha256": split["single_task_csv_sha256"],
            "split_sha256": sha256_file(split_path),
            "inner_train_rows": len(fold["inner_train_row_ids"]),
            "inner_validation_rows": len(fold["inner_val_row_ids"]),
            "outer_test_rows": len(fold["outer_test_row_ids"]),
        },
    )
    if run.settings.mode != "online":
        run.finish(exit_code=1)
        raise RuntimeError("W&B did not initialize in online mode")
    local_config = {
        "protocol": TRAINING_PROTOCOL,
        "split_schema": SPLIT_SCHEMA,
        "model": "PAGTN--STL",
        "task": args.task,
        "fold": args.fold_idx,
        "seed": args.seed,
        "selected_optuna_study": selected["study_name"],
        "selected_optuna_trial": selected["selected_trial"],
        "selected_optuna_value": selected["selected_value"],
        "selected_hyperparameters": params,
        "dataset_sha256": split["single_task_csv_sha256"],
        "split_path": str(split_path),
        "split_sha256": sha256_file(split_path),
        "frozen_config_manifest": str(manifest_path),
        "frozen_config_manifest_sha256": sha256_file(manifest_path),
        "inner_train_rows": len(fold["inner_train_row_ids"]),
        "inner_validation_rows": len(fold["inner_val_row_ids"]),
        "outer_test_rows": len(fold["outer_test_row_ids"]),
        "wandb_mode": run.settings.mode,
        "wandb_project": args.wandb_project,
        "wandb_run_id": run.id,
        "wandb_run_url": run.url,
    }
    (output_dir / "config.json").write_text(
        json.dumps(local_config, indent=2) + "\n", encoding="utf-8"
    )

    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=args.max_epochs,
        min_epochs=args.min_epochs,
        logger=[
            WandbLogger(experiment=run, log_model=False),
            CSVLogger(
                save_dir=args.local_log_root,
                name=args.task,
                version=f"fold{args.fold_idx}",
            ),
        ],
        callbacks=[
            checkpoint,
            LearningRateMonitor(logging_interval="epoch"),
            EarlyStopping(
                monitor="val_mae",
                mode="min",
                patience=args.patience,
                min_delta=args.min_delta,
            ),
        ],
        log_every_n_steps=500,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=False,
        default_root_dir=str(output_dir),
    )

    try:
        last_checkpoint = checkpoint_dir / "last.ckpt"
        resume_checkpoint = str(last_checkpoint) if last_checkpoint.is_file() else None
        trainer.fit(model, datamodule=data_module, ckpt_path=resume_checkpoint)
        if not checkpoint.best_model_path or checkpoint.best_model_score is None:
            raise RuntimeError("Training completed without an inner-validation checkpoint")

        inner_rows = trainer.validate(
            model,
            dataloaders=data_module.val_dataloader(),
            ckpt_path=checkpoint.best_model_path,
            verbose=True,
        )
        inner_metrics = {key: float(value) for key, value in inner_rows[0].items()}
        (output_dir / "inner_validation_metrics.json").write_text(
            json.dumps(inner_metrics, indent=2) + "\n", encoding="utf-8"
        )

        # The outer test is evaluated only after the checkpoint is fixed.
        batches = trainer.predict(
            model,
            dataloaders=data_module.test_dataloader(),
            ckpt_path=checkpoint.best_model_path,
            return_predictions=True,
        )
        predictions = prediction_frame(batches, args.task, args.fold_idx)
        predictions.to_csv(predictions_path, index=False)
        outer_mae = float(predictions["absolute_error"].mean())
        payload = {
            "protocol": TRAINING_PROTOCOL,
            "split_schema": SPLIT_SCHEMA,
            "task": args.task,
            "fold": args.fold_idx,
            "best_checkpoint": checkpoint.best_model_path,
            "best_inner_validation_mae": float(
                checkpoint.best_model_score.detach().cpu()
            ),
            "inner_validation_metrics": inner_metrics,
            "outer_test": {"n": int(len(predictions)), "mae": outer_mae},
            "outer_test_used_for_model_selection": False,
            "dataset_sha256": split["single_task_csv_sha256"],
            "split_sha256": sha256_file(split_path),
            "frozen_config_manifest_sha256": sha256_file(manifest_path),
        }
        metrics_path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        run.log({"outer_test/mae": outer_mae})
        run.summary.update(
            {
                "status": "COMPLETE",
                "best_checkpoint": checkpoint.best_model_path,
                "best_inner_validation_mae": payload["best_inner_validation_mae"],
                "outer_test_mae": outer_mae,
            }
        )
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
