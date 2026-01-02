#!/usr/bin/env python
import os
import argparse
import optuna
import torch

from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, EarlyStopping

#  log each trial to W&B (still nice for charts)
USE_WANDB = True
try:
    import wandb
    from pytorch_lightning.loggers import WandbLogger
except Exception:
    USE_WANDB = False

# Optional: pruning callback (Optuna may require optuna-integration in newer versions)
try:
    from optuna.integration import PyTorchLightningPruningCallback
    HAS_PRUNING = True
except Exception:
    try:
        from optuna_integration.pytorch_lightning import PyTorchLightningPruningCallback
        HAS_PRUNING = True
    except Exception:
        HAS_PRUNING = False

from datamodule import PagtnDataModuleMTL
from model import PAGTNLightning



SEARCH_SPACE = {
    "num_layers": [4, 6, 8],
    "num_heads": [3, 4, 5],
    "hidden_features": [512, 768, 1024],
    "dropout": [0.0, 0.1, 0.2],
    "learning_rate": [1e-3, 5e-4, 3e-4, 1e-4],
    "step_size": [30, 50, 70],
    "task_weights": [
        [4, 5, 1, 5],
        [6, 5, 2, 5],
        [3, 4, 1, 4],
        [5, 5, 2, 4],
    ],
}


def objective(trial: optuna.Trial) -> float:
    torch.set_float32_matmul_precision("medium")

    # Keep split consistent across trials so results are comparable
    # (same random_state -> same 90/10 split each trial)
    seed_everything(72, workers=True)

    # Sample hyperparameters (categorical to match your YAML exactly)
    num_layers = trial.suggest_categorical("num_layers", SEARCH_SPACE["num_layers"])
    num_heads = trial.suggest_categorical("num_heads", SEARCH_SPACE["num_heads"])
    hidden_features = trial.suggest_categorical("hidden_features", SEARCH_SPACE["hidden_features"])
    dropout = trial.suggest_categorical("dropout", SEARCH_SPACE["dropout"])
    learning_rate = trial.suggest_categorical("learning_rate", SEARCH_SPACE["learning_rate"])
    step_size = trial.suggest_categorical("step_size", SEARCH_SPACE["step_size"])
    task_weights = trial.suggest_categorical("task_weights", SEARCH_SPACE["task_weights"])

    # DataModule 
    dm = PagtnDataModuleMTL(
        csv_path=None,
        batch_size=12,
        split_ratio=0.1,
        stratify=True,
        random_state=72,
        num_workers=8,
        featurizer_kwargs={"max_length": 5},
        use_featurized=True,
        featurized_dir="data/featurized/ALL-KVVAN-ISORAMP-G-C-P-TRAIN",
    )

    model = PAGTNLightning(
        n_tasks=4,
        learning_rate=learning_rate,
        dropout=dropout,
        num_layers=num_layers,
        num_heads=num_heads,
        hidden_features=hidden_features,
        output_node_features=hidden_features,
        gamma=0.1,  
        step_size=step_size,
        task_weights=task_weights,
    )

    callbacks = [
        ModelCheckpoint(
            monitor="val_mae_avg",
            mode="min",
            save_top_k=1,
            filename=f"optuna-trial{trial.number}" + "-{epoch:02d}-{val_mae_avg:.4f}",
        ),
        LearningRateMonitor(logging_interval="epoch"),
        EarlyStopping(monitor="val_mae_avg", mode="min", patience=12),
    ]

    if HAS_PRUNING:
        callbacks.append(PyTorchLightningPruningCallback(trial, monitor="val_mae_avg"))

    logger = None
    if USE_WANDB:
        run = wandb.init(project="gcri", name=f"optuna-trial-{trial.number}", reinit=True)
        logger = WandbLogger(experiment=run, log_model=False)
        # log sampled params explicitly
        wandb.config.update(
            {
                "num_layers": num_layers,
                "num_heads": num_heads,
                "hidden_features": hidden_features,
                "dropout": dropout,
                "learning_rate": learning_rate,
                "step_size": step_size,
                "task_weights": task_weights,
            },
            allow_val_change=True,
        )

    trainer = Trainer(
        accelerator="auto",
        devices="auto",
        max_epochs=80,
        min_epochs=20,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=200,
        enable_progress_bar=True,
    )

    trainer.fit(model, datamodule=dm)

    # Evaluate best checkpoint 
    val_out = trainer.validate(model, datamodule=dm, ckpt_path="best")
    # val_out is a list of dicts, take first
    val_mae_avg = float(val_out[0]["val_mae_avg"])

    if USE_WANDB:
        wandb.log({"optuna_val_mae_avg": val_mae_avg})
        wandb.finish()

    return val_mae_avg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--study-name", type=str, default="gcri_optuna")
    parser.add_argument("--storage", type=str, default="sqlite:///optuna.db")  # lets you resume
    args = parser.parse_args()

    study = optuna.create_study(
        study_name=args.study_name,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=72),
        pruner=optuna.pruners.MedianPruner(n_warmup_steps=5),
        storage=args.storage,
        load_if_exists=True,
    )

    study.optimize(objective, n_trials=args.n_trials)

    print("\n✅ Best trial:")
    print("  value (val_mae_avg):", study.best_value)
    print("  params:", study.best_params)


if __name__ == "__main__":
    main()
