#!/usr/bin/env python
"""Controlled Optuna tuning for the eight-task GCRI-PAGTN model."""

import argparse
import json
from pathlib import Path

import optuna
import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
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
N_TASKS = len(TASK_ORDER)

SEARCH_SPACE = {
    "num_layers": [3, 4],
    "hidden_features": [256, 512, 768, 1024],
    "dropout": [0.1, 0.2, 0.3],
    "learning_rate": [1e-4, 3e-4, 5e-4, 1e-3],
    "step_size": [30, 40, 70, 80],
    "gamma": [0.1, 0.3, 0.5],
    "task_weight_scheme": ["equal", "balanced"],
}

# Label counts in multi_task_8RI_NIST_midpolar_full.csv, in TASK_ORDER.
TASK_LABEL_COUNTS = (406, 11049, 3569, 32068, 6294, 3434, 78, 54)
# Balanced weights are sqrt(N_max / N_t), rounded to one decimal place. These
# two fixed, predeclared schemes are the only task-loss alternatives evaluated.
TASK_WEIGHT_OPTIONS = {
    "equal": (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
    "balanced": (8.9, 1.7, 3.0, 1.0, 2.3, 3.1, 20.3, 24.4),
}


def validate_loaded_data(dm, min_val_labels):
    """Fail early if stale six-task tensors or an unusable split are loaded."""
    train_labels = dm.train_dataset.labels
    train_masks = dm.train_dataset.masks
    val_labels = dm.val_dataset.labels
    val_masks = dm.val_dataset.masks

    for split_name, labels, masks in (
        ("train", train_labels, train_masks),
        ("validation", val_labels, val_masks),
    ):
        if labels.ndim != 2 or labels.shape[1] != N_TASKS:
            raise ValueError(
                f"{split_name} labels have shape {tuple(labels.shape)}; "
                f"expected (*, {N_TASKS}). Re-run featurize_data_8task.py."
            )
        if masks.shape != labels.shape:
            raise ValueError(
                f"{split_name} mask shape {tuple(masks.shape)} does not match "
                f"label shape {tuple(labels.shape)}."
            )

    train_counts = train_masks.sum(dim=0).to(torch.int64).tolist()
    val_counts = val_masks.sum(dim=0).to(torch.int64).tolist()
    print("Training labels:", dict(zip(TASK_ORDER, train_counts)))
    print("Validation labels:", dict(zip(TASK_ORDER, val_counts)))

    too_small = {
        task: count
        for task, count in zip(TASK_ORDER, val_counts)
        if count < min_val_labels
    }
    if too_small:
        raise ValueError(
            f"Validation tasks below --min-val-labels={min_val_labels}: {too_small}. "
            "Increase --val-fraction or use a task-aware fixed split."
        )


class DataShapeValidationCallback(Callback):
    """Validate tensors after Lightning has prepared the DataModule once."""

    def __init__(self, min_val_labels):
        super().__init__()
        self.min_val_labels = min_val_labels

    def on_fit_start(self, trainer, pl_module):
        validate_loaded_data(trainer.datamodule, self.min_val_labels)


def build_shared_datamodule(args):
    """Load the immutable fixed-split dataset once per SLURM process."""
    dm = PagtnDataModuleMTL(
        csv_path=None,
        batch_size=args.batch_size,
        split_ratio=args.val_fraction,
        stratify=True,
        random_state=args.seed,
        num_workers=args.num_workers,
        featurizer_kwargs={"max_length": 5},
        use_featurized=True,
        featurized_dir=args.featurized_dir,
        split_cache_path=args.split_cache_path,
        fold_idx=0,
        include_metadata=False,
        task_order=TASK_ORDER,
    )
    dm.setup(stage="fit")
    validate_loaded_data(dm, args.min_val_labels)
    return dm


def objective(trial, args, dm):
    torch.set_float32_matmul_precision("medium")
    seed_everything(args.seed, workers=True)

    num_layers = trial.suggest_categorical("num_layers", SEARCH_SPACE["num_layers"])
    hidden_features = trial.suggest_categorical("hidden_features", SEARCH_SPACE["hidden_features"])
    dropout = trial.suggest_categorical("dropout", SEARCH_SPACE["dropout"])
    learning_rate = trial.suggest_categorical(
        "learning_rate", SEARCH_SPACE["learning_rate"]
    )
    step_size = trial.suggest_categorical("step_size", SEARCH_SPACE["step_size"])
    gamma = trial.suggest_categorical("gamma", SEARCH_SPACE["gamma"])
    task_weight_scheme = trial.suggest_categorical(
        "task_weight_scheme", SEARCH_SPACE["task_weight_scheme"]
    )
    task_weights = TASK_WEIGHT_OPTIONS[task_weight_scheme]

    print("\n========== Trial Parameters ==========")
    print("trial:", trial.number)
    print("task_order:", TASK_ORDER)
    print("task_weight_scheme:", task_weight_scheme)
    print("task_weights:", task_weights)
    print("featurized_dir:", args.featurized_dir)

    model = PAGTNLightning(
        n_tasks=N_TASKS,
        learning_rate=learning_rate,
        dropout=dropout,
        num_layers=num_layers,
        num_heads=4,
        hidden_features=hidden_features,
        output_node_features=hidden_features,
        gamma=gamma,
        step_size=step_size,
        task_weights=task_weights,
        log_train_task_metrics=args.log_train_task_metrics,
    )

    checkpoint = ModelCheckpoint(
        dirpath=args.checkpoint_dir,
        monitor="val_mae_avg",
        mode="min",
        save_top_k=1,
        save_weights_only=True,
        filename=f"8task-optuna-trial{trial.number}" + "-{epoch:02d}-{val_mae_avg:.4f}",
    )
    callbacks = [
        checkpoint,
        LearningRateMonitor(logging_interval="epoch"),
        EarlyStopping(
            monitor="val_mae_avg",
            mode="min",
            patience=args.patience,
            min_delta=args.min_delta,
        ),
    ]
    if PRUNING_AVAILABLE and not args.disable_pruning:
        callbacks.append(PyTorchLightningPruningCallback(trial, monitor="val_mae_avg"))

    run = None
    logger = CSVLogger(
        save_dir=args.local_log_dir,
        name=f"trial_{trial.number}",
    )
    if args.require_wandb and (not WANDB_AVAILABLE or args.disable_wandb):
        raise RuntimeError(
            "Online W&B logging is required, but W&B is unavailable or disabled."
        )
    if WANDB_AVAILABLE and not args.disable_wandb:
        try:
            run = wandb.init(
                project=args.wandb_project,
                name=f"{args.study_name}-trial{trial.number}",
                group=args.study_name,
                reinit=True,
                config={
                    "trial": trial.number,
                    "task_order": TASK_ORDER,
                    "task_label_counts": TASK_LABEL_COUNTS,
                    "task_weight_scheme": task_weight_scheme,
                    "task_weights": task_weights,
                    "val_fraction": args.val_fraction,
                    "featurized_dir": args.featurized_dir,
                    "split_cache_path": args.split_cache_path,
                    "shared_graph_cache_per_job": True,
                    "log_train_task_metrics": args.log_train_task_metrics,
                    "pruner_startup_trials": args.pruner_startup_trials,
                    "pruner_warmup_steps": args.pruner_warmup_steps,
                },
            )
        except Exception as exc:
            if args.require_wandb:
                raise RuntimeError(
                    "Online W&B initialization failed; refusing to run an "
                    "unmonitored Optuna trial."
                ) from exc
            print(
                "WARNING: W&B initialization failed; continuing this trial "
                f"with local CSV logging. Error: {exc!r}"
            )
            try:
                wandb.finish(exit_code=1, quiet=True)
            except Exception:
                pass
            run = None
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
            train_dataloaders=dm.train_dataloader(),
            val_dataloaders=dm.val_dataloader(),
        )
        if checkpoint.best_model_score is None:
            raise RuntimeError("No validation checkpoint score was recorded.")
        # This is the exact monitored value from the best validation epoch. An
        # extra checkpoint reload and full validation pass would duplicate it.
        val_mae_avg = float(checkpoint.best_model_score.detach().cpu())
        if run is not None:
            try:
                wandb.log({"optuna_val_mae_avg": val_mae_avg})
            except Exception as exc:
                print(f"WARNING: final W&B logging failed: {exc!r}")
    finally:
        if run is not None:
            try:
                wandb.finish()
            except Exception as exc:
                print(f"WARNING: W&B finalization failed: {exc!r}")

    print("\n========== Trial Result ==========")
    print("trial:", trial.number)
    print("val_mae_avg:", val_mae_avg)
    print("best_checkpoint:", checkpoint.best_model_path)
    return val_mae_avg


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--featurized-dir",
        default="data/featurized/multi_task_8RI_NIST_midpolar_full",
    )
    parser.add_argument(
        "--split-cache-path",
        default="data/splits/optuna_8task_full_80_20_seed72.json",
    )
    parser.add_argument("--study-name", default="MT_HP_8TASK_CONTROLLED_V1")
    parser.add_argument(
        "--storage", default="sqlite:///optuna_multi_task_8task_controlled_v1.db"
    )
    parser.add_argument(
        "--results-json",
        default="outputs/optuna_multi_task_8task_controlled_v1_best.json",
    )
    parser.add_argument(
        "--trials-csv",
        default="outputs/optuna_multi_task_8task_controlled_v1_trials.csv",
    )
    parser.add_argument(
        "--checkpoint-dir", default="checkpoints/optuna_8task_controlled"
    )
    parser.add_argument(
        "--local-log-dir",
        default="outputs/optuna_multi_task_8task_controlled_logs",
    )
    parser.add_argument("--target-complete-trials", type=int, default=60)
    parser.add_argument("--timeout-hours", type=float, default=6.0)
    parser.add_argument("--startup-trials", type=int, default=20)
    parser.add_argument("--pruner-startup-trials", type=int, default=5)
    parser.add_argument("--pruner-warmup-steps", type=int, default=25)
    parser.add_argument("--pruner-interval-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument(
        "--sampler-seed",
        type=int,
        default=None,
        help="Optuna RNG base seed; defaults to --seed when omitted.",
    )
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument("--min-val-labels", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--log-every-n-steps", type=int, default=200)
    parser.add_argument("--enable-progress-bar", action="store_true")
    parser.add_argument("--log-train-task-metrics", action="store_true")
    parser.add_argument("--wandb-project", default="GCRI-PAGTN-MTL-8Task-Optuna")
    parser.add_argument("--disable-wandb", action="store_true")
    parser.add_argument("--require-wandb", action="store_true")
    parser.add_argument("--disable-pruning", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    Path(args.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(args.local_log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.results_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.trials_csv).parent.mkdir(parents=True, exist_ok=True)

    # A newly constructed seeded sampler restarts its RNG sequence. Deriving the
    # resume seed from the persisted trial count prevents repeated startup
    # suggestions across separate SLURM jobs while remaining reproducible.
    try:
        existing_study = optuna.load_study(
            study_name=args.study_name,
            storage=args.storage,
        )
        existing_trial_count = len(existing_study.trials)
    except KeyError:
        existing_trial_count = 0
    base_sampler_seed = args.seed if args.sampler_seed is None else args.sampler_seed
    sampler_seed = base_sampler_seed + existing_trial_count
    print(
        f"Optuna sampler seed: {sampler_seed} "
        f"(base={base_sampler_seed}, existing_trials={existing_trial_count})"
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

    # Evaluate the earlier shared-space architecture once with equal weights as
    # a reproducible reference point inside the controlled search space.
    if not study.trials:
        study.enqueue_trial(
            {
                "num_layers": 3,
                "hidden_features": 512,
                "dropout": 0.1,
                "learning_rate": 5e-4,
                "gamma": 0.3,
                "step_size": 30,
                "task_weight_scheme": "equal",
            }
        )

    completed_before = sum(
        trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
    )
    if completed_before < args.target_complete_trials:
        dm = build_shared_datamodule(args)
        study.optimize(
            lambda trial: objective(trial, args, dm),
            n_trials=None,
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
        print(
            f"Study already has {completed_before} completed trials; "
            f"target is {args.target_complete_trials}."
        )

    result = {
        "study_name": args.study_name,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "task_order": list(TASK_ORDER),
        "task_label_counts": list(TASK_LABEL_COUNTS),
        "featurized_dir": args.featurized_dir,
        "split_cache_path": args.split_cache_path,
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "sampler_seed": base_sampler_seed,
        "pruner_startup_trials": args.pruner_startup_trials,
        "pruner_warmup_steps": args.pruner_warmup_steps,
        "pruner_interval_steps": args.pruner_interval_steps,
        "log_train_task_metrics": args.log_train_task_metrics,
        "enable_progress_bar": args.enable_progress_bar,
        "completed_trials": sum(
            trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials
        ),
        "target_complete_trials": args.target_complete_trials,
        "search_space": SEARCH_SPACE,
        "task_weight_options": {
            name: list(weights) for name, weights in TASK_WEIGHT_OPTIONS.items()
        },
    }
    with open(args.results_json, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    study.trials_dataframe().to_csv(args.trials_csv, index=False)

    print("\n========== Best trial ==========")
    print("val_mae_avg:", study.best_value)
    print("params:", study.best_params)
    print("saved:", args.results_json)
    print("trials:", args.trials_csv)


if __name__ == "__main__":
    main()
