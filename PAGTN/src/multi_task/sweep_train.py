#!/usr/bin/env python

import wandb
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import (
    LearningRateMonitor, 
    ModelCheckpoint
)
from pytorch_lightning.loggers import WandbLogger

from datamodule import PagtnDataModuleMTL
from model import PAGTNLightning



def sweep_train():
    """A single sweep run (one trial with one set of hyperparameters)."""
    torch.set_float32_matmul_precision("medium")

    # Initialize W&B
    run = wandb.init(project="gcri")   # <-- use correct project name
    config = wandb.config

    print("🚀 Running sweep with config:", dict(config))

    # -----------------------------
    # 1. Setup DataModule
    # -----------------------------
    dm = PagtnDataModuleMTL(
        csv_path=None,
        batch_size=12,
        split_ratio=0.1,          # 90/10 split (recommended for sweeps)
        stratify=True,
        random_state=72,
        num_workers=8,
        featurizer_kwargs={"max_length": 5},
        use_featurized=True,
        featurized_dir="data/featurized/ALL-KVVAN-ISORAMP-G-C-P-TRAIN",
    )


    # -----------------------------
    # 2. Build model using sweep hyperparameters
    # -----------------------------
    model = PAGTNLightning(
        n_tasks=4,
        learning_rate=config.learning_rate,
        dropout=config.dropout,
        num_layers=config.num_layers,
        num_heads=config.num_heads,
        hidden_features=config.hidden_features,
        output_node_features=config.hidden_features,
        gamma=0.1,                  # keep fixed
        step_size=config.step_size,
        task_weights=config.task_weights,
    )


    # -----------------------------
    # 3. Callbacks
    # -----------------------------
    checkpoint_callback = ModelCheckpoint(
        monitor="val_mae_avg",
        mode="min",
        save_top_k=1,
        filename="sweep-{epoch:02d}-{val_mae_avg:.4f}"
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    logger = WandbLogger(experiment=run, log_model=False)


    # -----------------------------
    # 4. Trainer
    # -----------------------------
    trainer = Trainer(
        accelerator="auto",
        devices="auto",
        max_epochs=80,
        min_epochs=20,
        logger=logger,
        callbacks=[checkpoint_callback, lr_monitor],
        log_every_n_steps=200,
    )


    # -----------------------------
    # 5. Run training
    # -----------------------------
    trainer.fit(model, datamodule=dm)

    # validate using the best checkpoint
    trainer.validate(model, datamodule=dm, ckpt_path="best")

    run.finish()



# IMPORTANT:
# W&B agent will directly run this file with hyperparameters,
# so we must call sweep_train() when executed.
if __name__ == "__main__":
    sweep_train()
