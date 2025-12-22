import os, json, gc, torch, pandas as pd
import wandb
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import (
    LearningRateMonitor, ModelCheckpoint, EarlyStopping
)
from pytorch_lightning.loggers import WandbLogger

from hparam import Hyperparameters
from model import GCN
from datamodule_kfold import SimpleGCNDataModuleKFold
from kfold_utils import make_group_kfold_splits


def free_cuda():
    torch.cuda.empty_cache()
    gc.collect()


def main():

    # -----------------------------
    # W&B SWEEP INIT
    # -----------------------------
    wandb.init()
    cfg = wandb.config

    csv_path = 'data/ALL-KVVAN-ISORAMP/ALL-KVVAN-ISORAMP-G-C-P-TRAIN.csv'
    save_dir = 'outputs/gcn_sweep_fast'
    folds_cache = 'outputs/splits/simplegcn_5folds.json'
    os.makedirs(save_dir, exist_ok=True)

    df = pd.read_csv(csv_path)

    # Load base HP and override with sweep values
    hp = Hyperparameters()

    hp.learning_rate = cfg.learning_rate
    hp.hidden_channels = cfg.hidden_channels        # NEW (list)
    hp.dropout = cfg.dropout
    hp.batch_size = cfg.batch_size
    hp.weight_decay = cfg.weight_decay
    hp.task_weights = cfg.task_weights

    # *** FAST SWEEP OVERRIDES ***
    hp.max_epoch = 80
    hp.min_epoch = 40
    hp.lr_patience = 5
    hp.lr_factor = 0.5

    # -----------------------------
    # Load 5-FOLD splits
    # -----------------------------
    folds = make_group_kfold_splits(
        df, n_splits=5, seed=hp.random_state, cache_path=folds_cache
    )
    FOLD_IDX = cfg.fold_idx

    print(f"===== SWEEP: Training Fold {FOLD_IDX} =====")

    seed_everything(hp.random_state, workers=True)
    torch.set_float32_matmul_precision("medium")

    # Data
    dm = SimpleGCNDataModuleKFold(
        df=df,
        folds=folds,
        fold_idx=FOLD_IDX,
        batch_size=hp.batch_size,
        num_workers=hp.num_workers,
        data_dir=os.path.dirname(csv_path)
    )
    dm.setup()

    # Model
    model = GCN(
        num_node_features=-1,
        hidden_channels=hp.hidden_channels,
        n_tasks=4,
        learning_rate=hp.learning_rate,
        weight_decay=hp.weight_decay,
        lr_factor=hp.lr_factor,
        lr_patience=hp.lr_patience,
        dropout=hp.dropout,
        task_weights=hp.task_weights,
    )

    # Logging
    logger = WandbLogger(
        project="GCRI-GCN-SWEEP-FAST",
        name=f"gcn_fold{FOLD_IDX}",
        save_dir="wandb_log"
    )

    fold_dir = os.path.join(save_dir, f"fold{FOLD_IDX}")
    os.makedirs(fold_dir, exist_ok=True)

    # Callbacks
    callbacks = [
        LearningRateMonitor(logging_interval="epoch"),

        ModelCheckpoint(
            dirpath=fold_dir,
            monitor="val_mae_unweight_avg",
            mode="min",
            save_top_k=1,
            filename="best",
        ),

        # FAST EARLY STOPPING BASED ON MAE
        EarlyStopping(
            monitor="val_mae_unweight_avg",
            patience=10,
            mode="min",
            min_delta=0.001,
        ),
    ]

    # Trainer
    trainer = Trainer(
        devices="auto",
        accelerator="auto",
        max_epochs=hp.max_epoch,
        min_epochs=hp.min_epoch,
        logger=logger,
        callbacks=callbacks,
        precision="16-mixed",
        log_every_n_steps=50,
    )

    trainer.fit(model, datamodule=dm)
    val_metrics = trainer.validate(model, datamodule=dm, ckpt_path="best")

    # Sweep metric
    wandb.log({"val_mae_unweight_avg": val_metrics[0]["val_mae_unweight_avg"]})

    free_cuda()


if __name__ == "__main__":
    main()
