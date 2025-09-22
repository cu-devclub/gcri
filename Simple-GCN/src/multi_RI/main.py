import os
import torch
from datamodule import MTL_MoleculeDataModule
from model import GCN
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning import Trainer
from hparam import Hyperparameters
import wandb

torch.set_float32_matmul_precision('medium')

def train_mtl(data_dir: str, hparams: Hyperparameters, run_name: str):
    """Train the MTL GCN model with the given parameters and data."""
    print('Running in check mode:', hparams.check_mode)
    print(f'Training on data: {data_dir} | Run name: {run_name}')

    # Initialize the data module
    data_module = MTL_MoleculeDataModule(
        csv_path=data_dir,
        batch_size=hparams.batch_size,
        num_workers=hparams.num_workers,
        val_size=hparams.val_size,
        random_state=hparams.random_state
    )

    # Initialize the model
    model = GCN(
        num_node_features=-1,  # auto-detect
        hidden_channels=hparams.hidden_channels,
        n_tasks=4,  # Four tasks: NP-KV, P-KV, NP-VAN, P-VAN
        learning_rate=hparams.learning_rate,
        weight_decay=hparams.weight_decay,
        lr_factor=hparams.lr_factor,
        lr_patience=hparams.lr_patience,
        dropout=hparams.dropout,
        task_weights=hparams.task_weights,
    )

    # Set up callbacks and logger
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    wandb_logger = WandbLogger(project='GCRI-GCN-MTL', save_dir='wandb_log', name=run_name)
    check_point = ModelCheckpoint(monitor='val_loss')

    # Initialize the trainer
    trainer = Trainer(
        devices='auto',
        accelerator='auto',
        max_epochs=hparams.max_epoch,
        min_epochs=hparams.min_epoch,
        logger=wandb_logger,
        callbacks=[lr_monitor, check_point],
        fast_dev_run=hparams.check_mode,
        log_every_n_steps=300
    )

    # Train and validate the model
    trainer.fit(model, datamodule=data_module)
    trainer.validate(model, datamodule=data_module, ckpt_path='best')

    # Finish the W&B run
    wandb.finish()

if __name__ == '__main__':
    train_dirs = ['data/ALL-KVVAN-ISORAMP/ALL-KVVAN-ISORAMP-G-C-P-TRAIN.csv']

    for data_dir in train_dirs:
        hparams = Hyperparameters()
        for idx in range(2, 10):  # Train 10 times with different splits
            run_name = data_dir.split('/')[-2] + f'-run-{idx}'
            hparams.random_state = idx * 2 + 69  # Update random seed for each run
            train_mtl(data_dir, hparams, run_name)
