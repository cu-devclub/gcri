import os, json, gc
import torch
import pandas as pd
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import (
    LearningRateMonitor,
    ModelCheckpoint,
    EarlyStopping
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

    # ----------------------------
    # Paths
    # ----------------------------
    csv_path = 'data/ALL-KVVAN-ISORAMP/ALL-KVVAN-ISORAMP-G-C-P-TRAIN.csv'
    save_dir = 'outputs/simplegcn_kfold'
    folds_cache = 'outputs/splits/simplegcn_5folds.json'
    os.makedirs(save_dir, exist_ok=True)

    # ----------------------------
    # Hyperparameters
    # ----------------------------
    hp = Hyperparameters()
    df = pd.read_csv(csv_path)

    # ----------------------------
    # Build/load K-fold splits
    # ----------------------------
    folds = make_group_kfold_splits(
        df,
        n_splits=5,
        seed=hp.random_state,
        cache_path=folds_cache
    )

    # Seed
    seed_everything(hp.random_state, workers=True)
    torch.set_float32_matmul_precision('medium')

    print("==== Starting 5-Fold GCN MTL Training ====")

    for fold_idx, _ in enumerate(folds):

        print(f'\n==== Fold {fold_idx+1}/{len(folds)} ====')
        free_cuda()

        # ----------------------------
        # Fold-specific save directory
        # ----------------------------
        fold_dir = os.path.join(save_dir, f'fold{fold_idx}')
        os.makedirs(fold_dir, exist_ok=True)

        # ----------------------------
        # Logger (one run per fold)
        # ----------------------------
        logger = WandbLogger(
            project='GCRI-GCN-MTL',
            name=f'GCN-MTL-KFold{fold_idx}',
            save_dir='wandb_log'
        )

        # ----------------------------
        # Data Module
        # ----------------------------
        dm = SimpleGCNDataModuleKFold(
            df=df,
            folds=folds,
            fold_idx=fold_idx,
            batch_size=hp.batch_size,
            num_workers=hp.num_workers,
            data_dir=os.path.dirname(csv_path)
        )
        dm.setup()

        # ----------------------------
        # Model
        # ----------------------------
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

        # ----------------------------
        # Callbacks
        # ----------------------------
        callbacks = [

        LearningRateMonitor(logging_interval='epoch'),

        # Save best based on val_loss (MSE) ==> stable, same as PAGTN
        ModelCheckpoint(
            dirpath=fold_dir,
            monitor='val_loss',
            mode='min',
            save_top_k=1,
            filename='best',
            save_last=True
        ),

        EarlyStopping(
            monitor='val_loss',
            mode='min',
            patience=80,      # <-- more patience for multi-task; GCN converges slow
            min_delta=1.0,
            verbose=True
        )
    ]


        # ----------------------------
        # Trainer
        # ----------------------------
        trainer = Trainer(
        devices='auto',
        accelerator='auto',
        max_epochs=hp.max_epoch,   # 500
        min_epochs=hp.min_epoch,   # 300
        logger=logger,
        callbacks=callbacks,
        precision='16-mixed',
        log_every_n_steps=200
)


        # ----------------------------
        # Train + Validate
        # ----------------------------
        trainer.fit(model, datamodule=dm)
        trainer.validate(model, datamodule=dm, ckpt_path='best')

        # ----------------------------
        # Cleanup
        # ----------------------------
        del model, dm
        free_cuda()

    print(f'\n==== All folds complete. Results saved in {save_dir} ====')


if __name__ == '__main__':
    main()
