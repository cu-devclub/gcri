# main_kfold_all_single.py

import os, gc
import torch
import pandas as pd
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from hparam import Hyperparameters
from model import GCN                      # SINGLE-TASK GCN
from kfold_utils import make_group_kfold_splits
from data_module_kfold_single import SingleTaskDataModuleKFold


def free_cuda():
    torch.cuda.empty_cache()
    gc.collect()


def main():
    # === SINGLE-TASK TARGETS ===
    tasks = [
        {
            "name": "NP-KV",
            "csv": "data/NP_KV_ISO/NP-KV-ISO-G-C-P-TRAIN.csv",
            "target_col": "ri"
        },
        {
            "name": "P-KV",
            "csv": "data/P_KV_ISO/P-KV-ISO-G-C-P-TRAIN.csv",
            "target_col": "ri"
        },
        {
            "name": "NP-VAN",
            "csv": "data/NP_VAN_RAMP/NP-VAN-RAMP-G-C-P-TRAIN.csv",
            "target_col": "ri"
        },
        {
            "name": "P-VAN",
            "csv": "data/P_VAN_RAMP/P-VAN-RAMP-G-C-P-TRAIN.csv",
            "target_col": "ri"
        }
    ]

    hp = Hyperparameters()
    seed_everything(hp.random_state, workers=True)
    torch.set_float32_matmul_precision('medium')

    for task in tasks:

        task_name = task["name"]
        csv_path = task["csv"]
        target_col = task["target_col"]

        print(f"\n==============================================")
        print(f"       RUNNING 5-FOLD FOR TASK: {task_name}")
        print("==============================================\n")

        save_dir = f"outputs/gcn_single_kfold/{task_name}"
        folds_cache = f"outputs/splits/{task_name}_5folds.json"

        os.makedirs(save_dir, exist_ok=True)

        df = pd.read_csv(csv_path)

        # Create grouped splits
        folds = make_group_kfold_splits(
            df,
            n_splits=5,
            seed=hp.random_state,
            cache_path=folds_cache
        )

        logger = WandbLogger(
            project="GCRI-GCN-SINGLE",
            name=f"GCN-{task_name}-KFold",
            save_dir="wandb_log"
        )

        # === LOOP OVER 5 FOLDS ===
        for fold_idx in range(5):
            print(f"\n=============== {task_name}: FOLD {fold_idx+1}/5 ===============\n")
            free_cuda()

            fold_dir = os.path.join(save_dir, f"fold{fold_idx}")
            os.makedirs(fold_dir, exist_ok=True)

            dm = SingleTaskDataModuleKFold(
                df=df,
                folds=folds,
                fold_idx=fold_idx,
                batch_size=hp.batch_size,
                num_workers=hp.num_workers,
                data_dir=os.path.dirname(csv_path),
                target_col=target_col
            )
            dm.setup()

            model = GCN(
                num_node_features=-1,
                hidden_channels=hp.hidden_channels,
                n_tasks=1,
                learning_rate=hp.learning_rate,
                weight_decay=hp.weight_decay,
                lr_factor=hp.lr_factor,
                lr_patience=hp.lr_patience,
                dropout=hp.dropout
            )

            callbacks = [
                LearningRateMonitor(logging_interval="epoch"),
                ModelCheckpoint(
                    dirpath=fold_dir,
                    filename="best",
                    monitor="val_loss",
                    mode="min",
                    save_top_k=1
                )
            ]

            trainer = Trainer(
                devices="auto",
                accelerator="auto",
                max_epochs=hp.max_epoch,
                min_epochs=hp.min_epoch,
                logger=logger,
                callbacks=callbacks,
                precision="16-mixed",
                log_every_n_steps=200
            )

            trainer.fit(model, datamodule=dm)
            trainer.validate(model, datamodule=dm, ckpt_path="best")

            del model, dm
            free_cuda()

        print(f"\n==== Completed all 5 folds for: {task_name} ====\n")

    print("\n==============================")
    print("  ALL 4 SINGLE-TASK MODELS DONE!")
    print("==============================\n")


if __name__ == "__main__":
    main()
