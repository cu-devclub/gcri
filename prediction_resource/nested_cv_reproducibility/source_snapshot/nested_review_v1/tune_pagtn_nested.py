#!/usr/bin/env python
"""Run one queued PAGTN candidate for the strict nested comparison."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import optuna
import torch
import wandb
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
sys.path[:0] = [str(SRC / "multi_task"), str(SRC / "single_task"), str(HERE)]

from datamodule import PagtnDataModuleMTL  # noqa: E402
from model import PAGTNLightning  # noqa: E402
from single_task_datamodule_8task import PagtnSingleTaskDataModule  # noqa: E402
from single_task_model_8task import PAGTNSingleTaskLightning  # noqa: E402

from manage_studies import counts, storage_url  # noqa: E402
from protocol import (  # noqa: E402
    INTERNAL_TASK_ORDER,
    TARGET_COMPLETE,
    load_candidates,
    parameters,
    sha256,
    study_name,
)


SEARCH_SPACE = {
    "num_layers": [3, 4],
    "hidden_features": [256, 512, 768, 1024],
    "dropout": [0.1, 0.2, 0.3],
    "learning_rate": [1e-4, 3e-4, 5e-4, 1e-3],
    "step_size": [30, 40, 70, 80],
    "gamma": [0.1, 0.3, 0.5],
    "task_weight_scheme": ["equal", "balanced"],
}
TASK_WEIGHTS = {
    "equal": (1.0,) * 8,
    "balanced": (8.9, 1.7, 3.0, 1.0, 2.3, 3.1, 20.3, 24.4),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("MTL", "STL"), required=True)
    parser.add_argument("--task", choices=INTERNAL_TASK_ORDER)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--outer-split", type=Path, required=True)
    parser.add_argument("--featurized-dir", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--wandb-project", default="GCRI-Nested10-V1")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-dir", type=Path, default=Path("wandb"))
    parser.add_argument("--run-attempt", default="v1")
    parser.add_argument("--enable-progress-bar", action="store_true")
    parser.add_argument("--trials-this-run", type=int, default=1)
    return parser.parse_args()


def study_directory(args: argparse.Namespace) -> Path:
    path = args.study_root.resolve() / "pagtn" / args.mode.lower() / f"fold_{args.fold}"
    if args.task:
        path /= args.task
    return path


def build_data(args: argparse.Namespace):
    if args.mode == "MTL":
        if args.task is not None:
            raise ValueError("MTL must not specify --task")
        if args.featurized_dir is None:
            raise ValueError("MTL requires --featurized-dir")
        dm = PagtnDataModuleMTL(
            csv_path=None,
            batch_size=args.batch_size,
            split_ratio=0.2,
            stratify=True,
            random_state=args.seed,
            num_workers=args.num_workers,
            featurizer_kwargs={"max_length": 5},
            use_featurized=True,
            featurized_dir=str(args.featurized_dir),
            split_cache_path=str(args.outer_split),
            fold_idx=args.fold,
            include_metadata=False,
        )
    else:
        if args.task is None or args.csv is None or args.featurized_dir is None:
            raise ValueError("STL requires --task, --csv, and --featurized-dir")
        dm = PagtnSingleTaskDataModule(
            csv_path=args.csv,
            featurized_dir=args.featurized_dir,
            split_cache_path=args.outer_split,
            task=args.task,
            fold_idx=args.fold,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=False,
            include_metadata=False,
        )
    dm.setup(stage="fit")
    if getattr(dm, "test_dataset", None) is None:
        raise RuntimeError("Strict three-way split was not loaded")
    return dm


def suggest(trial: optuna.Trial, mode: str) -> dict:
    names = tuple(SEARCH_SPACE) if mode == "MTL" else tuple(SEARCH_SPACE)[:-1]
    return {
        name: trial.suggest_categorical(name, SEARCH_SPACE[name])
        for name in names
    }


def objective(
    trial: optuna.Trial, args: argparse.Namespace, data_module,
    candidate_payload: dict,
) -> float:
    torch.set_float32_matmul_precision("medium")
    seed_everything(args.seed, workers=True)
    params = suggest(trial, args.mode)
    candidate_id = int(trial.user_attrs["candidate_id"])
    expected = parameters(candidate_payload["pagtn"][candidate_id], args.mode.lower())
    if params != expected:
        raise RuntimeError(f"Queued candidate mismatch: {params} != {expected}")
    directory = study_directory(args)
    trial_dir = directory / "checkpoints" / f"trial_{trial.number}"
    trial_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = ModelCheckpoint(
        dirpath=trial_dir,
        monitor="val_mae_avg" if args.mode == "MTL" else "val_mae",
        mode="min",
        save_top_k=1,
        save_last=True,
        save_weights_only=False,
        filename="best-{epoch:03d}-{step}",
    )
    callbacks = [
        checkpoint,
        LearningRateMonitor(logging_interval="epoch"),
        EarlyStopping(
            monitor="val_mae_avg" if args.mode == "MTL" else "val_mae",
            mode="min", patience=args.patience, min_delta=args.min_delta,
        ),
    ]
    common = dict(
        learning_rate=params["learning_rate"],
        dropout=params["dropout"],
        num_layers=params["num_layers"],
        num_heads=4,
        hidden_features=params["hidden_features"],
        output_node_features=params["hidden_features"],
        gamma=params["gamma"],
        step_size=params["step_size"],
    )
    if args.mode == "MTL":
        model = PAGTNLightning(
            n_tasks=8,
            task_weights=TASK_WEIGHTS[params["task_weight_scheme"]],
            log_train_task_metrics=False,
            **common,
        )
    else:
        model = PAGTNSingleTaskLightning(**common)
    args.wandb_dir.resolve().mkdir(parents=True, exist_ok=True)
    name = study_name("PAGTN", args.mode, args.fold, args.task)
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=f"{name}-candidate{candidate_id}-trial{trial.number}",
        group=name,
        job_type="nested-candidate-selection",
        dir=str(args.wandb_dir.resolve()),
        reinit=True,
        settings=wandb.Settings(init_timeout=300),
        tags=["PAGTN", args.mode, f"fold-{args.fold}", "nested10-v1"],
        config={
            "candidate_id": candidate_id,
            "params": params,
            "fold": args.fold,
            "task": args.task,
            "seed": args.seed,
            "outer_split": str(args.outer_split.resolve()),
            "outer_split_sha256": sha256(args.outer_split),
            "candidate_file_sha256": sha256(args.candidates),
            "outer_test_used_for_selection": False,
            "pruner": "NopPruner",
            "max_epochs": args.max_epochs,
            "min_epochs": args.min_epochs,
            "patience": args.patience,
            "min_delta": args.min_delta,
        },
    )
    logger = WandbLogger(experiment=run, log_model=False)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    resume = trial.user_attrs.get("resume_checkpoint")
    try:
        trainer = Trainer(
            accelerator="gpu" if torch.cuda.is_available() else "cpu",
            devices=1,
            max_epochs=args.max_epochs,
            min_epochs=args.min_epochs,
            logger=logger,
            callbacks=callbacks,
            log_every_n_steps=200,
            enable_progress_bar=args.enable_progress_bar,
            enable_model_summary=False,
            deterministic=False,
        )
        trainer.fit(
            model,
            train_dataloaders=data_module.train_dataloader(),
            val_dataloaders=data_module.val_dataloader(),
            ckpt_path=resume,
        )
        if checkpoint.best_model_score is None:
            raise RuntimeError("No best validation checkpoint was recorded")
        value = float(checkpoint.best_model_score.detach().cpu())
        elapsed = time.monotonic() - started
        last_checkpoint = trial_dir / "last.ckpt"
        if not last_checkpoint.is_file() or not checkpoint.best_model_path:
            raise RuntimeError("Best or resumable checkpoint is absent")
        trial.set_user_attr("best_checkpoint", checkpoint.best_model_path)
        trial.set_user_attr("resume_checkpoint", str(last_checkpoint.resolve()))
        trial.set_user_attr("elapsed_seconds", elapsed)
        trial.set_user_attr("epochs_completed", int(trainer.current_epoch + 1))
        max_gpu_memory = (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        )
        trial.set_user_attr("max_gpu_memory_allocated_bytes", max_gpu_memory)
        (trial_dir / "trial_manifest.json").write_text(
            json.dumps({
                "candidate_id": candidate_id,
                "params": params,
                "objective": value,
                "best_checkpoint": checkpoint.best_model_path,
                "resume_checkpoint": str(last_checkpoint.resolve()),
                "elapsed_seconds": elapsed,
                "max_gpu_memory_allocated_bytes": max_gpu_memory,
                "outer_split_sha256": sha256(args.outer_split),
                "candidate_file_sha256": sha256(args.candidates),
                "outer_test_used_for_selection": False,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        run.summary.update({
            "objective": value,
            "elapsed_seconds": elapsed,
            "best_checkpoint": checkpoint.best_model_path,
            "resume_checkpoint": str(last_checkpoint.resolve()),
            "max_gpu_memory_allocated_bytes": max_gpu_memory,
        })
        return value
    finally:
        run.finish()


def main() -> None:
    args = parse_args()
    if args.mode == "STL" and args.task is None:
        raise ValueError("STL requires --task")
    payload = load_candidates(args.candidates.resolve())
    directory = study_directory(args)
    database = directory / "study.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(
            f"Initialize the isolated study before GPU use: {database}"
        )
    name = study_name("PAGTN", args.mode, args.fold, args.task)
    study = optuna.load_study(study_name=name, storage=storage_url(database))
    state_counts = counts(study)
    if state_counts["RUNNING"]:
        raise RuntimeError(f"Study already contains a RUNNING trial: {state_counts}")
    if state_counts["COMPLETE"] >= TARGET_COMPLETE:
        print(f"{name} is already complete")
        return
    if not state_counts["WAITING"]:
        raise RuntimeError("No queued candidate remains; run the repair helper")
    data_module = build_data(args)
    if args.trials_this_run <= 0:
        raise ValueError("--trials-this-run must be positive")
    study.optimize(
        lambda trial: objective(trial, args, data_module, payload),
        n_trials=min(args.trials_this_run, TARGET_COMPLETE - state_counts["COMPLETE"]),
        gc_after_trial=True,
    )
    print(json.dumps(counts(study), indent=2))


if __name__ == "__main__":
    main()

