#!/usr/bin/env python
"""Controlled PAGTN single-task Optuna tuning for one of eight endpoints."""

import argparse
import json
import time
from pathlib import Path

import optuna
import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

try:
    import wandb
    from pytorch_lightning.loggers import WandbLogger
    WANDB_AVAILABLE = True
except Exception:
    WANDB_AVAILABLE = False

try:
    from optuna.integration import PyTorchLightningPruningCallback
    PRUNING_AVAILABLE = True
except Exception:
    try:
        from optuna_integration.pytorch_lightning import PyTorchLightningPruningCallback
        PRUNING_AVAILABLE = True
    except Exception:
        PRUNING_AVAILABLE = False

from single_task_datamodule_8task import PagtnSingleTaskDataModule
from single_task_model_8task import PAGTNSingleTaskLightning


TASK_ORDER = ("SP-KV", "NP-KV", "P-KV", "SP-VAN", "NP-VAN", "P-VAN", "MP-KV", "MP-VAN")
TASK_LABEL_COUNTS = dict(zip(TASK_ORDER, (406, 11049, 3569, 32068, 6294, 3434, 78, 54)))
SEARCH_SPACE = {
    "num_layers": [3, 4],
    "hidden_features": [256, 512, 768, 1024],
    "dropout": [0.1, 0.2, 0.3],
    "learning_rate": [1e-4, 3e-4, 5e-4, 1e-3],
    "step_size": [30, 40, 70, 80],
    "gamma": [0.1, 0.3, 0.5],
}
MTL_SELECTED_ARCHITECTURE = {
    "num_layers": 3,
    "hidden_features": 1024,
    "dropout": 0.1,
    "learning_rate": 3e-4,
    "step_size": 70,
    "gamma": 0.3,
}


def build_datamodule(args):
    data_module = PagtnSingleTaskDataModule(
        csv_path=args.csv,
        featurized_dir=args.featurized_dir,
        split_cache_path=args.split_cache_path,
        task=args.task,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        include_metadata=False,
    )
    data_module.setup(stage="fit")
    validation_count = len(data_module.val_dataset)
    if validation_count < args.min_val_labels:
        raise ValueError(
            f"{args.task}: validation count {validation_count} is below "
            f"--min-val-labels={args.min_val_labels}"
        )
    return data_module


def objective(trial, args, data_module):
    torch.set_float32_matmul_precision("medium")
    seed_everything(args.seed, workers=True)
    params = {
        name: trial.suggest_categorical(name, choices)
        for name, choices in SEARCH_SPACE.items()
    }
    print("\n========== Controlled STL trial ==========")
    print("task:", args.task)
    print("trial:", trial.number)
    print("params:", params)
    print("training_rows:", len(data_module.train_dataset))
    print("validation_rows:", len(data_module.val_dataset))

    model = PAGTNSingleTaskLightning(
        **params,
        num_heads=4,
        output_node_features=params["hidden_features"],
    )
    checkpoint = ModelCheckpoint(
        dirpath=args.checkpoint_dir,
        monitor="val_mae",
        mode="min",
        save_top_k=1,
        save_weights_only=True,
        filename=f"{args.task}-stl-optuna-trial{trial.number}" + "-{epoch:03d}-{val_mae:.4f}",
    )
    callbacks = [
        checkpoint,
        LearningRateMonitor(logging_interval="epoch"),
        EarlyStopping(
            monitor="val_mae", mode="min", patience=args.patience,
            min_delta=args.min_delta,
        ),
    ]
    if PRUNING_AVAILABLE and not args.disable_pruning:
        callbacks.append(PyTorchLightningPruningCallback(trial, monitor="val_mae"))

    run = None
    logger = CSVLogger(save_dir=args.local_log_dir, name=f"trial_{trial.number}")
    if args.require_wandb and (not WANDB_AVAILABLE or args.disable_wandb):
        raise RuntimeError("Online W&B is required but unavailable or disabled")
    if WANDB_AVAILABLE and not args.disable_wandb:
        last_wandb_error = None
        for attempt in range(1, args.wandb_init_attempts + 1):
            try:
                run = wandb.init(
                    project=args.wandb_project,
                    name=f"{args.study_name}-trial{trial.number}",
                    group=args.study_name,
                    reinit=True,
                    settings=wandb.Settings(init_timeout=args.wandb_init_timeout),
                    config={
                        "task": args.task,
                        "trial": trial.number,
                        "task_rows": TASK_LABEL_COUNTS[args.task],
                        "fixed_split": args.split_cache_path,
                        "featurized_dir": args.featurized_dir,
                        "search_space": SEARCH_SPACE,
                        "max_epochs": args.max_epochs,
                        "min_epochs": args.min_epochs,
                        "patience": args.patience,
                        "seed": args.seed,
                    },
                )
                break
            except Exception as exc:
                last_wandb_error = exc
                print(
                    f"WARNING: W&B initialization attempt {attempt}/"
                    f"{args.wandb_init_attempts} failed: {exc!r}"
                )
                try:
                    wandb.finish(exit_code=1, quiet=True)
                except Exception:
                    pass
                run = None
                if attempt < args.wandb_init_attempts:
                    time.sleep(10)
        if run is None:
            if args.require_wandb:
                raise RuntimeError("Online W&B initialization failed") from last_wandb_error
            print(f"WARNING: W&B initialization failed: {last_wandb_error!r}")
        else:
            logger = WandbLogger(experiment=run, log_model=False)

    try:
        trainer = Trainer(
            accelerator="auto",
            devices="auto",
            max_epochs=args.max_epochs,
            min_epochs=args.min_epochs,
            logger=logger,
            callbacks=callbacks,
            log_every_n_steps=args.log_every_n_steps,
            enable_progress_bar=args.enable_progress_bar,
            enable_model_summary=False,
            deterministic=False,
        )
        trainer.fit(
            model,
            train_dataloaders=data_module.train_dataloader(),
            val_dataloaders=data_module.val_dataloader(),
        )
        if checkpoint.best_model_score is None:
            raise RuntimeError("No validation checkpoint score was recorded")
        best_mae = float(checkpoint.best_model_score.detach().cpu())
        trial.set_user_attr("best_checkpoint", checkpoint.best_model_path)
        if run is not None:
            wandb.log({"optuna_val_mae": best_mae})
    finally:
        if run is not None:
            try:
                wandb.finish()
            except Exception as exc:
                print(f"WARNING: W&B finalization failed: {exc!r}")

    print("best_val_mae:", best_mae)
    print("best_checkpoint:", checkpoint.best_model_path)
    return best_mae


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASK_ORDER)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--featurized-dir", required=True)
    parser.add_argument("--split-cache-path", required=True)
    parser.add_argument("--study-name", required=True)
    parser.add_argument("--storage", required=True)
    parser.add_argument("--results-json", required=True)
    parser.add_argument("--trials-csv", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--local-log-dir", required=True)
    parser.add_argument("--target-complete-trials", type=int, default=34)
    parser.add_argument("--timeout-hours", type=float, default=6.0)
    parser.add_argument("--startup-trials", type=int, default=20)
    parser.add_argument("--pruner-startup-trials", type=int, default=5)
    parser.add_argument("--pruner-warmup-steps", type=int, default=25)
    parser.add_argument("--pruner-interval-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--sampler-seed", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-val-labels", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--log-every-n-steps", type=int, default=200)
    parser.add_argument("--enable-progress-bar", action="store_true")
    parser.add_argument("--wandb-project", default="GCRI-PAGTN-STL-8Task-Optuna")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--require-wandb", action="store_true")
    parser.add_argument("--disable-pruning", action="store_true")
    parser.add_argument("--wandb-init-attempts", type=int, default=3)
    parser.add_argument("--wandb-init-timeout", type=int, default=300)
    return parser.parse_args()


def main():
    args = parse_args()
    for directory in (
        args.checkpoint_dir,
        args.local_log_dir,
        str(Path(args.results_json).parent),
        str(Path(args.trials_csv).parent),
    ):
        Path(directory).mkdir(parents=True, exist_ok=True)

    try:
        existing = optuna.load_study(study_name=args.study_name, storage=args.storage)
        existing_trial_count = len(existing.trials)
    except KeyError:
        existing_trial_count = 0
    base_seed = args.seed if args.sampler_seed is None else args.sampler_seed
    sampler_seed = base_seed + existing_trial_count
    print(
        f"Optuna sampler seed: {sampler_seed} "
        f"(base={base_seed}, existing_trials={existing_trial_count})"
    )
    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=sampler_seed,
            n_startup_trials=args.startup_trials,
            multivariate=True,
            n_ei_candidates=48,
        ),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=args.pruner_startup_trials,
            n_warmup_steps=args.pruner_warmup_steps,
            interval_steps=args.pruner_interval_steps,
        ),
        storage=args.storage,
        load_if_exists=True,
    )
    # Predeclared cross-design reference: evaluate the selected MTL shared
    # architecture once for every endpoint before TPE chooses configurations.
    if not study.trials:
        study.enqueue_trial(MTL_SELECTED_ARCHITECTURE)

    completed_before = sum(
        trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
    )
    if completed_before < args.target_complete_trials:
        data_module = build_datamodule(args)
        study.optimize(
            lambda trial: objective(trial, args, data_module),
            timeout=args.timeout_hours * 3600,
            callbacks=[
                optuna.study.MaxTrialsCallback(
                    args.target_complete_trials,
                    states=(optuna.trial.TrialState.COMPLETE,),
                )
            ],
            gc_after_trial=True,
        )
    else:
        print(f"Study already has {completed_before} completed trials")

    result = {
        "study_name": args.study_name,
        "task": args.task,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "best_trial": study.best_trial.number,
        "best_checkpoint": study.best_trial.user_attrs.get("best_checkpoint"),
        "completed_trials": sum(
            trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
        ),
        "target_complete_trials": args.target_complete_trials,
        "csv": args.csv,
        "featurized_dir": args.featurized_dir,
        "split_cache_path": args.split_cache_path,
        "seed": args.seed,
        "sampler_seed_base": base_seed,
        "search_space": SEARCH_SPACE,
        "predeclared_mtl_architecture_reference": MTL_SELECTED_ARCHITECTURE,
    }
    with open(args.results_json, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    study.trials_dataframe().to_csv(args.trials_csv, index=False)
    print("\n========== Best controlled STL trial ==========")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
