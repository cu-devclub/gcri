#!/usr/bin/env python
"""Train one fixed-config PAGTN STL or MTL fold/seed."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import wandb
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from protocol import (  # noqa: E402
    DATASET_SHA256, INTERNAL_TASK_ORDER, PROTOCOL_TAG, load_fixed_config,
    run_key, sha256, split_expected_hash,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-root", type=Path, required=True)
    parser.add_argument("--fixed-config", type=Path, required=True)
    parser.add_argument("--scheme", choices=("primary", "morgan_cluster"), required=True)
    parser.add_argument("--mode", choices=("mtl", "stl"), required=True)
    parser.add_argument("--task", choices=INTERNAL_TASK_ORDER)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--seed", type=int, choices=(72,), required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--featurized-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--local-log-root", type=Path, required=True)
    parser.add_argument("--wandb-dir", type=Path, required=True)
    parser.add_argument("--wandb-project", default="GCRI-Fixed-C4-Structural-V2-Seed72")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--min-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--min-delta", type=float)
    parser.add_argument("--enable-progress-bar", action="store_true")
    parser.add_argument("--run-suffix", default="")
    return parser.parse_args()


def metadata_values(batch: dict, key: str, size: int):
    value = batch.get(key)
    if value is None:
        return [None] * size
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    elif isinstance(value, tuple):
        value = list(value)
    elif not isinstance(value, list):
        value = [value] * size
    if len(value) != size:
        raise ValueError(f"Metadata field {key} has {len(value)} values, expected {size}")
    return value


def prediction_frame(batches, mode: str, task: str | None, fold: int, seed: int) -> pd.DataFrame:
    rows = []
    for batch in batches:
        truth = batch["y_true"].detach().cpu().numpy()
        prediction = batch["y_pred"].detach().cpu().numpy()
        mask = batch["mask"].detach().cpu().numpy()
        if mode == "stl":
            truth = truth.reshape(-1, 1)
            prediction = prediction.reshape(-1, 1)
            mask = mask.reshape(-1, 1)
            tasks = (task,)
            inchi_key = "inchi"
        else:
            tasks = INTERNAL_TASK_ORDER
            inchi_key = "InChI"
        size = truth.shape[0]
        row_ids = metadata_values(batch, "row_id", size)
        inchis = metadata_values(batch, inchi_key, size)
        for row_index in range(size):
            for task_index, task_name in enumerate(tasks):
                if int(mask[row_index, task_index]) != 1:
                    continue
                rows.append({
                    "protocol": PROTOCOL_TAG,
                    "backbone": "pagtn",
                    "scheme": None,
                    "mode": mode,
                    "task": task_name,
                    "fold": fold,
                    "seed": seed,
                    "row_id": int(row_ids[row_index]),
                    "inchi": str(inchis[row_index]),
                    "y_true": float(truth[row_index, task_index]),
                    "y_pred": float(prediction[row_index, task_index]),
                })
    frame = pd.DataFrame(rows)
    if frame.empty or frame[["task", "fold", "seed", "inchi", "y_true", "y_pred"]].isna().any().any():
        raise RuntimeError("PAGTN prediction frame is empty or incomplete")
    return frame


def validate_split(args: argparse.Namespace, csv_path: Path, split_path: Path) -> dict:
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    if args.mode == "mtl":
        if sha256(csv_path) != DATASET_SHA256 or payload.get("dataset_sha256") != DATASET_SHA256:
            raise RuntimeError("MTL dataset/split hash mismatch")
        if sha256(split_path) != split_expected_hash(args.scheme):
            raise RuntimeError("MTL split hash differs from frozen protocol")
        if tuple(payload.get("task_order", ())) != INTERNAL_TASK_ORDER:
            raise RuntimeError("MTL task order changed")
    else:
        if payload.get("task") != args.task or payload.get("single_task_csv_sha256") != sha256(csv_path):
            raise RuntimeError("STL dataset/split identity mismatch")
        if payload.get("combined_dataset_sha256") != DATASET_SHA256:
            raise RuntimeError("STL split was not derived from the frozen combined dataset")
        if payload.get("scheme") != args.scheme:
            raise RuntimeError("STL split scheme mismatch")
    if len(payload.get("folds", [])) != 5:
        raise RuntimeError("Expected five folds")
    fold = payload["folds"][args.fold]
    parts = [set(map(int, fold[name])) for name in (
        "inner_train_row_ids", "inner_val_row_ids", "outer_test_row_ids"
    )]
    if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
        raise RuntimeError("Training, validation, and outer-test partitions overlap")
    if set.union(*parts) != set(range(int(payload["total_rows"]))):
        raise RuntimeError("Split does not cover all rows")
    return payload


def main() -> None:
    args = parse_args()
    if (args.mode == "stl") != (args.task is not None):
        raise ValueError("STL requires --task; MTL must not specify it")
    pagtn_root = args.pagtn_root.resolve()
    sys.path[:0] = [str(pagtn_root / "src" / "multi_task"), str(pagtn_root / "src" / "single_task"), str(pagtn_root)]
    from datamodule import PagtnDataModuleMTL
    from model import PAGTNLightning
    from single_task_datamodule_8task import PagtnSingleTaskDataModule
    from single_task_model_8task import PAGTNSingleTaskLightning

    config_path = args.fixed_config.resolve()
    config = load_fixed_config(config_path)
    training = config["training"]
    max_epochs = args.max_epochs or training["max_epochs"]
    min_epochs = args.min_epochs or training["min_epochs"]
    patience = args.patience or training["patience"]
    min_delta = args.min_delta if args.min_delta is not None else training["min_delta"]
    csv_path, split_path = args.csv.resolve(), args.split.resolve()
    for path in (csv_path, split_path, config_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not args.featurized_dir.resolve().is_dir():
        raise FileNotFoundError(args.featurized_dir)
    split = validate_split(args, csv_path, split_path)
    key = run_key("pagtn", args.scheme, args.mode, args.fold, args.seed, args.task) + args.run_suffix
    target = args.task or "ALL"
    output_dir = args.output_root.resolve() / args.scheme / "pagtn" / args.mode / target / f"fold_{args.fold}" / f"seed_{args.seed}"
    checkpoint_dir = args.checkpoint_root.resolve() / args.scheme / "pagtn" / args.mode / target / f"fold_{args.fold}" / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "outer_test_predictions.csv"
    metrics_path = output_dir / "metrics.json"
    if prediction_path.is_file() and metrics_path.is_file():
        print(f"{key} already complete")
        return

    batch_size = training["batch_size"]
    if args.mode == "mtl":
        data_module = PagtnDataModuleMTL(
            csv_path=None, batch_size=batch_size, stratify=False, random_state=args.seed,
            num_workers=args.num_workers, featurizer_kwargs={"max_length": 5},
            use_featurized=True, featurized_dir=str(args.featurized_dir.resolve()),
            split_cache_path=str(split_path), fold_idx=args.fold, include_metadata=True,
        )
    else:
        data_module = PagtnSingleTaskDataModule(
            csv_path=csv_path, featurized_dir=args.featurized_dir.resolve(),
            split_cache_path=split_path, task=args.task, fold_idx=args.fold,
            batch_size=batch_size, num_workers=args.num_workers, pin_memory=False,
            include_metadata=True,
        )
    data_module.setup("fit")
    if data_module.test_dataset is None:
        raise RuntimeError("Outer-test data were not loaded")

    params = config["pagtn"]
    common = dict(
        learning_rate=params["learning_rate"], dropout=params["dropout"],
        num_layers=params["num_layers"], num_heads=4,
        hidden_features=params["hidden_features"],
        output_node_features=params["hidden_features"],
        gamma=params["gamma"], step_size=params["step_size"],
    )
    if args.mode == "mtl":
        model = PAGTNLightning(n_tasks=8, task_weights=(1.0,) * 8,
                               log_train_task_metrics=False, **common)
        monitor = "val_mae_avg"
    else:
        model = PAGTNSingleTaskLightning(**common)
        monitor = "val_mae"
    seed_everything(args.seed, workers=True)
    torch.set_float32_matmul_precision("medium")
    checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir, monitor=monitor, mode="min", save_top_k=1,
        save_last=True, save_weights_only=False,
        filename=f"{key}-best-{{epoch:03d}}-{{step}}",
    )
    callbacks = [
        checkpoint, LearningRateMonitor(logging_interval="epoch"),
        EarlyStopping(monitor=monitor, mode="min", patience=patience, min_delta=min_delta),
    ]
    args.wandb_dir.resolve().mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=args.wandb_project, entity=args.wandb_entity, name=key, id=key,
        resume="allow", group=f"{PROTOCOL_TAG}-{args.scheme}-pagtn-{args.mode}",
        job_type="fixed-structural-comparison", dir=str(args.wandb_dir.resolve()),
        reinit=True, settings=wandb.Settings(init_timeout=300),
        config={
            "protocol": PROTOCOL_TAG, "run_key": key, "candidate_id": 4,
            "scheme": args.scheme, "mode": args.mode, "task": args.task,
            "fold": args.fold, "seed": args.seed, "params": params,
            "task_weights": "equal" if args.mode == "mtl" else None,
            "fixed_config_sha256": sha256(config_path),
            "dataset_sha256": sha256(csv_path), "split_sha256": sha256(split_path),
            "outer_test_used_for_selection": False,
        },
    )
    if run.settings.mode != "online":
        run.finish(exit_code=1)
        raise RuntimeError("W&B did not initialize in online mode")
    (output_dir / "config.json").write_text(json.dumps({
        "protocol": PROTOCOL_TAG, "run_key": key, "candidate_id": 4,
        "scheme": args.scheme, "backbone": "pagtn", "mode": args.mode,
        "task": args.task, "fold": args.fold, "seed": args.seed,
        "params": params, "training": training,
        "fixed_config": str(config_path), "fixed_config_sha256": sha256(config_path),
        "csv": str(csv_path), "csv_sha256": sha256(csv_path),
        "split": str(split_path), "split_sha256": sha256(split_path),
        "wandb_run_url": run.url,
    }, indent=2) + "\n", encoding="utf-8")
    logger = [WandbLogger(experiment=run, log_model=False), CSVLogger(
        save_dir=str(args.local_log_root.resolve()), name=key
    )]
    trainer = Trainer(
        accelerator="gpu", devices=1, max_epochs=max_epochs, min_epochs=min_epochs,
        logger=logger, callbacks=callbacks, log_every_n_steps=500,
        enable_progress_bar=args.enable_progress_bar, enable_model_summary=False,
        deterministic=False, default_root_dir=str(output_dir),
    )
    started = time.monotonic()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        last = checkpoint_dir / "last.ckpt"
        trainer.fit(model, datamodule=data_module, ckpt_path=str(last) if last.is_file() else None)
        if not checkpoint.best_model_path or checkpoint.best_model_score is None or not last.is_file():
            raise RuntimeError("Best or resumable checkpoint is absent")
        batches = trainer.predict(
            model, dataloaders=data_module.test_dataloader(),
            ckpt_path=checkpoint.best_model_path, return_predictions=True,
        )
        frame = prediction_frame(batches, args.mode, args.task, args.fold, args.seed)
        frame["scheme"] = args.scheme
        frame.to_csv(prediction_path, index=False)
        endpoint_mae = frame.assign(error=(frame.y_true - frame.y_pred).abs()).groupby("task").error.mean().to_dict()
        payload = {
            "protocol": PROTOCOL_TAG, "run_key": key, "candidate_id": 4,
            "scheme": args.scheme, "backbone": "pagtn", "mode": args.mode,
            "task": args.task, "fold": args.fold, "seed": args.seed,
            "best_checkpoint": checkpoint.best_model_path,
            "resume_checkpoint": str(last.resolve()),
            "best_inner_validation_mae": float(checkpoint.best_model_score.detach().cpu()),
            "epochs_completed": int(trainer.current_epoch),
            "optimizer_updates": int(trainer.global_step),
            "trainable_parameters": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
            "outer_test_endpoint_mae": endpoint_mae,
            "runtime_seconds": time.monotonic() - started,
            "max_gpu_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
            "fixed_config_sha256": sha256(config_path), "split_sha256": sha256(split_path),
            "outer_test_used_for_selection": False,
        }
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        run.summary.update({"status": "COMPLETE", **payload})
    finally:
        run.finish()


if __name__ == "__main__":
    main()
