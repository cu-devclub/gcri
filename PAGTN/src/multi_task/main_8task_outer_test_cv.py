#!/usr/bin/env python
"""Train one PAGTN-MTL fold with an untouched outer-test partition."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import wandb
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger

from datamodule import PagtnDataModuleMTL
from model import PAGTNLightning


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
TASK_WEIGHT_OPTIONS = {
    "equal": (1.0,) * 8,
    "balanced": (8.9, 1.7, 3.0, 1.0, 2.3, 3.1, 20.3, 24.4),
}
SPLIT_SCHEMA = "gcri_pagtn_outer_test_cv_v1"
FROZEN_CONFIG_SCHEMA = "gcri_pagtn_first30_complete_frozen_v1"
TRAINING_PROTOCOL = "gcri_pagtn_outer_test_cv_first30_v2"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_values(batch_out, key, n):
    value = batch_out.get(key)
    if value is None:
        return [None] * n
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    elif isinstance(value, tuple):
        value = list(value)
    elif not isinstance(value, list):
        value = [value] * n
    if len(value) != n:
        raise ValueError(f"Metadata field {key!r} has length {len(value)}, expected {n}")
    return value


def validate_split(csv_path: Path, split_path: Path, fold_idx: int):
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    if payload.get("schema") != SPLIT_SCHEMA:
        raise ValueError(f"Expected split schema {SPLIT_SCHEMA!r}")
    if payload.get("task_order") != list(TASK_ORDER):
        raise ValueError("Split task order does not match the PAGTN tensor order")
    if payload.get("n_splits") != 5 or len(payload.get("folds", [])) != 5:
        raise ValueError("Expected five complete outer folds")
    if payload.get("dataset_sha256") != sha256_file(csv_path):
        raise ValueError("Dataset SHA-256 differs from the strict split manifest")
    fold = payload["folds"][fold_idx]
    if int(fold.get("fold", fold_idx)) != fold_idx:
        raise ValueError("Fold identity mismatch")
    partitions = [
        set(map(int, fold["inner_train_row_ids"])),
        set(map(int, fold["inner_val_row_ids"])),
        set(map(int, fold["outer_test_row_ids"])),
    ]
    if partitions[0] & partitions[1] or partitions[0] & partitions[2] or partitions[1] & partitions[2]:
        raise ValueError("Inner-train, inner-validation, and outer-test IDs overlap")
    if len(set.union(*partitions)) != payload.get("total_rows"):
        raise ValueError("Three-way fold does not cover every molecular identity")
    return payload, fold


def prediction_frame(batches, fold_idx: int) -> pd.DataFrame:
    rows = []
    for batch_out in batches:
        y_true = batch_out["y_true"].detach().cpu().numpy()
        y_pred = batch_out["y_pred"].detach().cpu().numpy()
        masks = batch_out["mask"].detach().cpu().numpy()
        n = y_true.shape[0]
        metadata = {
            key: metadata_values(batch_out, key, n)
            for key in (
                "row_id",
                "dataset_index",
                "pt_name",
                "smiles",
                "canonical_smiles",
                "InChI",
                "compound_name",
            )
        }
        for row_index in range(n):
            for task_index, task in enumerate(TASK_ORDER):
                truth = float(y_true[row_index, task_index])
                prediction = float(y_pred[row_index, task_index])
                observed = int(masks[row_index, task_index])
                rows.append(
                    {
                        "fold": fold_idx,
                        "partition": "outer_test",
                        "row_id": int(metadata["row_id"][row_index]),
                        "dataset_index": int(metadata["dataset_index"][row_index]),
                        "pt_name": metadata["pt_name"][row_index],
                        "InChI": metadata["InChI"][row_index],
                        "compound_name": metadata["compound_name"][row_index],
                        "smiles": metadata["smiles"][row_index],
                        "canonical_smiles": metadata["canonical_smiles"][row_index],
                        "task_index": task_index,
                        "task": task,
                        "y_true": truth,
                        "y_pred": prediction,
                        "mask": observed,
                        "absolute_error": abs(truth - prediction) if observed else None,
                    }
                )
    return pd.DataFrame(rows)


def outer_test_metrics(frame: pd.DataFrame) -> dict:
    labeled = frame.loc[frame["mask"] == 1].copy()
    tasks = {}
    for task in TASK_ORDER:
        subset = labeled.loc[labeled["task"] == task]
        if subset.empty:
            raise RuntimeError(f"Outer test has no observed labels for {task}")
        tasks[task] = {
            "n": int(len(subset)),
            "mae": float(subset["absolute_error"].mean()),
        }
    return {
        "macro_mae": float(sum(item["mae"] for item in tasks.values()) / len(tasks)),
        "tasks": tasks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-idx", type=int, required=True, choices=range(5))
    parser.add_argument(
        "--csv", default="data/multi_task_8RI_NIST_midpolar_full.csv"
    )
    parser.add_argument(
        "--featurized-dir",
        default="data/featurized/multi_task_8RI_NIST_midpolar_full",
    )
    parser.add_argument(
        "--split-cache",
        default="data/splits/outer_test_cv_v1/mtl8_outer_test_k5_seed72.json",
    )
    parser.add_argument(
        "--frozen-config-manifest",
        default="outputs/pagtn_first30_complete_frozen_manifest.json",
    )
    parser.add_argument(
        "--output-root", default="outputs/mtl8_outer_test_cv_first30_v2"
    )
    parser.add_argument(
        "--checkpoint-root", default="checkpoints/mtl8_outer_test_cv_first30_v2"
    )
    parser.add_argument(
        "--local-log-root", default="outputs/mtl8_outer_test_cv_first30_v2_logs"
    )
    parser.add_argument(
        "--wandb-project", default="GCRI-PAGTN-MTL-OuterTest-CV-First30-V2"
    )
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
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
    split, fold = validate_split(csv_path, split_path, args.fold_idx)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != FROZEN_CONFIG_SCHEMA:
        raise ValueError("PAGTN frozen-configuration manifest schema mismatch")
    if manifest.get("selection_complete_trial_count") != 30:
        raise ValueError("PAGTN configuration was not frozen from 30 COMPLETE trials")
    selected = manifest.get("mtl", {})
    if selected.get("selection_complete_trial_count") != 30:
        raise ValueError("PAGTN-MTL selection window is not 30 COMPLETE trials")
    params = selected.get("selected_params", {})
    expected_params = {
        "num_layers", "hidden_features", "dropout", "learning_rate",
        "step_size", "gamma", "task_weight_scheme",
    }
    if set(params) != expected_params:
        raise ValueError(f"Unexpected frozen PAGTN-MTL hyperparameters: {params}")
    if params["task_weight_scheme"] not in TASK_WEIGHT_OPTIONS:
        raise ValueError(f"Unknown task-weight scheme: {params['task_weight_scheme']}")
    task_weights = TASK_WEIGHT_OPTIONS[params["task_weight_scheme"]]

    output_dir = Path(args.output_root) / f"fold{args.fold_idx}"
    checkpoint_dir = Path(args.checkpoint_root) / f"fold{args.fold_idx}"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "outer_test_metrics.json"
    prediction_path = output_dir / "outer_test_predictions_labeled.csv"
    if metrics_path.is_file() and prediction_path.is_file():
        print(f"Fold {args.fold_idx} is complete; preserving existing outputs")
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
        featurized_dir=args.featurized_dir,
        split_cache_path=str(split_path),
        fold_idx=args.fold_idx,
        include_metadata=True,
    )
    data_module.setup("fit")
    if data_module.test_dataset is None:
        raise RuntimeError("Strict outer-test split was not loaded")

    model = PAGTNLightning(
        n_tasks=8,
        learning_rate=params["learning_rate"],
        dropout=params["dropout"],
        num_layers=params["num_layers"],
        num_heads=4,
        hidden_features=params["hidden_features"],
        output_node_features=params["hidden_features"],
        gamma=params["gamma"],
        step_size=params["step_size"],
        task_weights=task_weights,
        log_train_task_metrics=False,
    )
    checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        monitor="val_mae_avg",
        mode="min",
        save_top_k=1,
        save_last=True,
        save_weights_only=False,
        filename=f"mtl8-outer-fold{args.fold_idx}" + "-{epoch:03d}-{val_mae_avg:.4f}",
    )
    early_stop = EarlyStopping(
        monitor="val_mae_avg",
        mode="min",
        patience=args.patience,
        min_delta=args.min_delta,
    )

    run_id = f"pagtn-mtl8-outer-test-first30-v2-fold{args.fold_idx}-seed{args.seed}"
    run = wandb.init(
        project=args.wandb_project,
        name=run_id,
        id=run_id,
        resume="allow",
        group="PAGTN-MTL8-OuterTest-CV-First30-V2-seed72",
        reinit=True,
        settings=wandb.Settings(init_timeout=300),
        config={
            "protocol": TRAINING_PROTOCOL,
            "split_schema": SPLIT_SCHEMA,
            "fold": args.fold_idx,
            "seed": args.seed,
            "task_order": TASK_ORDER,
            "task_weights": task_weights,
            "selected_optuna_study": selected["study_name"],
            "selected_optuna_trial": selected["selected_trial"],
            "selected_optuna_value": selected["selected_value"],
            "selected_hyperparameters": params,
            "hyperparameter_status": "frozen_best_of_earliest_30_complete_trials",
            "frozen_config_manifest_sha256": sha256_file(manifest_path),
            "dataset_sha256": split["dataset_sha256"],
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
        "model": "GCRI--MTL (PAGTN)",
        "fold": args.fold_idx,
        "seed": args.seed,
        "selected_optuna_study": selected["study_name"],
        "selected_optuna_trial": selected["selected_trial"],
        "selected_optuna_value": selected["selected_value"],
        "selected_hyperparameters": params,
        "task_weights": list(task_weights),
        "frozen_config_manifest": str(manifest_path),
        "frozen_config_manifest_sha256": sha256_file(manifest_path),
        "dataset_sha256": split["dataset_sha256"],
        "split_path": str(split_path),
        "split_sha256": sha256_file(split_path),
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
                name=f"fold{args.fold_idx}",
            ),
        ],
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="epoch"), early_stop],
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

        # Record the checkpoint-selection performance on the inner validation
        # partition.  The outer test loader has not been called before this point.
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

        # One terminal evaluation of the already selected checkpoint.
        batches = trainer.predict(
            model,
            dataloaders=data_module.test_dataloader(),
            ckpt_path=checkpoint.best_model_path,
            return_predictions=True,
        )
        frame = prediction_frame(batches, args.fold_idx)
        frame.to_csv(output_dir / "outer_test_predictions_all_tasks.csv", index=False)
        labeled = frame.loc[frame["mask"] == 1].copy()
        labeled.to_csv(prediction_path, index=False)
        metrics = outer_test_metrics(frame)
        payload = {
            "protocol": TRAINING_PROTOCOL,
            "split_schema": SPLIT_SCHEMA,
            "fold": args.fold_idx,
            "best_checkpoint": checkpoint.best_model_path,
            "best_inner_validation_macro_mae": float(
                checkpoint.best_model_score.detach().cpu()
            ),
            "inner_validation_metrics": inner_metrics,
            "outer_test": metrics,
            "outer_test_used_for_model_selection": False,
            "dataset_sha256": split["dataset_sha256"],
            "split_sha256": sha256_file(split_path),
            "frozen_config_manifest_sha256": sha256_file(manifest_path),
        }
        metrics_path.write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        run.log({"outer_test/macro_mae": metrics["macro_mae"]})
        for task, task_metrics in metrics["tasks"].items():
            run.log({f"outer_test/mae/{task}": task_metrics["mae"]})
        run.summary.update(
            {
                "status": "COMPLETE",
                "best_checkpoint": checkpoint.best_model_path,
                "best_inner_validation_macro_mae": payload[
                    "best_inner_validation_macro_mae"
                ],
                "outer_test_macro_mae": metrics["macro_mae"],
            }
        )
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
