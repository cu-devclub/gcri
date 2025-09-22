# main.py
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
import wandb
from datamodule import PagtnDataModuleMTL
from model import PAGTNLightning

def train_model(csv_path='data/ALL-KVVAN-ISORAMP-G-C-P-TRAIN.csv', use_featurized=False, featurized_dir=None, random_state=72, debug_mode=False, fullrun_debug=False, run_name=None):
    torch.set_float32_matmul_precision('medium')

    featurized_dir = "data/featurized/debug_multitask" if debug_mode else featurized_dir # not yet have debug multitask featurized data
    csv_path = "data/debug_multitask.csv" if debug_mode else csv_path

    batch_size = 12
    batch_size = 5 if debug_mode else batch_size

    stratify = False if debug_mode else True

    print("Initializing DataModule for multitask...")
    data_module = PagtnDataModuleMTL(
        csv_path=csv_path,
        batch_size=batch_size,
        split_ratio=0.1,
        stratify=stratify,
        random_state=random_state, # Cross-validation seed
        num_workers=8 if not debug_mode else 0,
        featurizer_kwargs={"max_length": 5},
        use_featurized=use_featurized,
        featurized_dir=featurized_dir,
    )

    print("Initializing the PAGTNLightning model (multitask)")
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
        task_weights=[6, 5, 2, 5] # [3.25, 10.5, 1.0, 10.5] [NPKV, PKV, NPVAN, PVAN]
    )

    check_point = ModelCheckpoint(monitor='val_loss', save_top_k=1, mode='min')
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    if not debug_mode:
        wandb_logger = WandbLogger(project='GCRI-PAGTN-MTL', save_dir='wandb_log', name=run_name)
        # wandb_logger.watch(model, log='all', log_freq=1000)

    print("Initializing the trainer...")
    trainer = Trainer(
        devices='auto',
        accelerator='auto',
        max_epochs=200,
        min_epochs=70,
        logger=wandb_logger if not debug_mode else False,
        callbacks=[lr_monitor, check_point] if not debug_mode else None,
        fast_dev_run=debug_mode and not fullrun_debug,
        log_every_n_steps=500,
    )

    print("Starting training...")
    trainer.fit(model, datamodule=data_module)
    if not debug_mode:
        trainer.validate(model, datamodule=data_module, ckpt_path='best')
    
    # Finish the W&B run
    wandb.finish()

if __name__ == "__main__":
    for idx in range(4,5):
        run_name = f"MTL-batch12-run_2-{idx}"
        random_state = idx * 7 + 72
        train_model(csv_path=None, 
                    use_featurized=True, 
                    featurized_dir="data/featurized/ALL-KVVAN-ISORAMP-G-C-P-TRAIN", 
                    random_state=random_state, 
                    run_name=run_name)

# if __name__ == "__main__":
#     train_model(csv_path=None,
#                 use_featurized=True, 
#                 featurized_dir="data/featurized/ALL-KVVAN-ISORAMP-G-C-P-TRAIN", 
#                 random_state=72,
#                 run_name="[Combine]-MTL-batch12")
