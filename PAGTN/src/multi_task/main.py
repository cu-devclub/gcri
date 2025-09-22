# updated main.py for K folds
import os
import torch
import random
import numpy as np
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
import wandb

from datamodule import PagtnDataModuleMTL
from model import PAGTNLightning
from splits import build_or_load_splits  # added for loading k-folds splits

def set_global_seed(seed: int):
    seed_everything(seed, workers=True) #Ensures random number generators start from the same point.
    torch.use_deterministic_algorithms(False)  # True can slow DGL ops; keep False unless you need bitwise reproducibility
    torch.backends.cudnn.deterministic = False # allows PyTorch to use the fastest algorithm, even if results vary at the floating-point bit level.
    torch.backends.cudnn.benchmark = True # When True, cuDNN benchmarks different algorithms on your hardware and picks the fastest one.

def train_one_fold(
    featurized_dir,
    split_cache_path,
    fold_idx,
    run_name,
    random_state=72,
    debug_mode=False
):
    torch.set_float32_matmul_precision('medium')
    set_global_seed(random_state + fold_idx)  # different fold, slightly different seed, but deterministic per fold

    batch_size = 5 if debug_mode else 12
    stratify = False if debug_mode else True

    print(f"[Fold {fold_idx}] Init DataModule (multitask)...")
    data_module = PagtnDataModuleMTL(
        csv_path=None,  # not used in featurized path
        batch_size=batch_size,
        split_ratio=0.1,                 # ignored because we pass split_cache_path+fold_idx
        stratify=stratify,
        random_state=random_state,
        num_workers=0 if debug_mode else 8,
        featurizer_kwargs={"max_length": 5},
        use_featurized=True,
        featurized_dir=featurized_dir,
        split_cache_path=split_cache_path,  # New
        fold_idx=fold_idx                   # New
    )

    print("Init PAGTNLightning (multitask)")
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
        task_weights=[6, 5, 2, 5]  # [NPKV, PKV, NPVAN, PVAN]
    )

    check_point = ModelCheckpoint(monitor='val_loss', save_top_k=1, mode='min')
    lr_monitor = LearningRateMonitor(logging_interval='epoch')

    if not debug_mode:
        wandb_logger = WandbLogger(project='GCRI-PAGTN-MTL',
                                   save_dir='wandb_log',
                                   name=run_name)
    else:
        wandb_logger = False

    print(f"[Fold {fold_idx}] Init Trainer...")
    trainer = Trainer(
        devices='auto',
        accelerator='auto',
        max_epochs=200,
        min_epochs=70,
        logger=wandb_logger if not debug_mode else False,
        callbacks=[lr_monitor, check_point] if not debug_mode else None,
        fast_dev_run=debug_mode,
        log_every_n_steps=500,
    )

    print(f"[Fold {fold_idx}] Start training...")
    trainer.fit(model, datamodule=data_module)
    if not debug_mode:
        trainer.validate(model, datamodule=data_module, ckpt_path='best')
        wandb.finish()

def main():
    # === configure paths ===
    featurized_dir = "data/featurized/ALL-KVVAN-ISORAMP-G-C-P-TRAIN"
    split_cache_path = "data/splits/ALL-KVVAN-ISORAMP-G-C-P-TRAIN-splits.json"

    # === build or load splits (K-fold) ===
    K = 5
    SEED = 72
    payload = build_or_load_splits(
        featurized_dir=featurized_dir,
        cache_path=split_cache_path,
        n_splits=K,
        seed=SEED,
        use_stratify=True
    )
    print(f"Loaded/created {K}-fold splits:", payload["meta"])

    # === run all folds (multitask) ===
    for fold_idx in range(K):
        run_name = f"MTL-batch12-k{K}-fold{fold_idx}-seed{SEED}"
        train_one_fold(
            featurized_dir=featurized_dir,
            split_cache_path=split_cache_path,
            fold_idx=fold_idx,
            run_name=run_name,
            random_state=SEED,
            debug_mode=False
        )

if __name__ == "__main__":
    main()
