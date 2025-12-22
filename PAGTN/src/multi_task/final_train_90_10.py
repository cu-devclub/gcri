#!/usr/bin/env python
### retrain final PAGTN MTL model on simple 90/10 train-val split (no folds) for external data prediction
import torch
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
import wandb

from datamodule import PagtnDataModuleMTL
from model import PAGTNLightning


def set_global_seed(seed: int):
    seed_everything(seed, workers=True)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def train_final_model(
    featurized_dir,
    run_name="FINAL-PAGTN-MTL-90_10",
    seed=72,
    debug_mode=False,
):

    torch.set_float32_matmul_precision("medium")
    set_global_seed(seed)

    batch_size = 12 if not debug_mode else 4

    print("\n===================================================")
    print(" 🔧 Final Training: simple 90/10 train–val split")
    print("     (no folds, no split JSON)")
    print("===================================================\n")

    # ⚠️ Notice: NO split_cache_path, NO fold_idx
    data_module = PagtnDataModuleMTL(
        csv_path=None,
        batch_size=batch_size,
        split_ratio=0.1,          # 10% validation
        stratify=True,
        random_state=seed,        # fixed → reproducible split
        num_workers=8,
        featurizer_kwargs={"max_length": 5},
        use_featurized=True,
        featurized_dir=featurized_dir,
        split_cache_path=None,
        fold_idx=None,
    )

    print("\n🧠 Initializing Final PAGTN Model with best hyperparameters...")
    model = PAGTNLightning(
        n_tasks=4,
        learning_rate=5e-4,
        dropout=0.1,
        num_layers=6,
        num_heads=4,
        hidden_features=768,
        output_node_features=768,
        gamma=0.1,
        step_size=70,
        task_weights=[6, 5, 2, 5],  # [NP-KV, P-KV, NP-VAN, P-VAN]
    )

    ckpt_callback = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="FINAL-PAGTN-best-no-folds",
    )

    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    wandb_logger = False
    if not debug_mode:
        wandb_logger = WandbLogger(
            project="GCRI-PAGTN-MTL",
            save_dir="wandb_log",
            name=run_name,
        )

    print("\n🚀 Starting training...")
    trainer = Trainer(
        accelerator="auto",
        devices="auto",
        max_epochs=200,
        min_epochs=70,
        logger=wandb_logger,
        callbacks=[lr_monitor, ckpt_callback],
        log_every_n_steps=300,
        fast_dev_run=debug_mode,
    )

    trainer.fit(model, datamodule=data_module)

    print("\n📊 Running final validation on 10% split...")
    trainer.validate(model, datamodule=data_module, ckpt_path="best")

    if not debug_mode:
        wandb.finish()

    print("\n===================================================")
    print(" 🎉 FINAL MODEL TRAINING COMPLETE (no folds)")
    print(" Best checkpoint saved at:")
    print("   ", ckpt_callback.best_model_path)
    print("===================================================\n")


def main():
    featurized_dir = "data/featurized/ALL-KVVAN-ISORAMP-G-C-P-TRAIN"

    train_final_model(
        featurized_dir=featurized_dir,
        run_name="FINAL-MTL-PAGTN-90_10-no-folds",
        seed=72,
        debug_mode=False,
    )


if __name__ == "__main__":
    main()
