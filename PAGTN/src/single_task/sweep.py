import wandb
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
import wandb
from datamodule import PagtnDataModuleSingleTask
from model import PAGTNLightning

SWEEP_CONFIG = {
    "method": "grid",
    "metric": {
        "name": "val_mae",  # Metric to optimize from the logs
        "goal": "minimize"
    },
    "parameters": {

        "num_layers": {
            "values": [2, 4, 6]
        },
        "num_heads": {
            "values": [1, 2, 3, 4]
        },
        "hidden_features": {
            "values": [768, 1024]
        },
        "gamma": {
            "values": [0.1, 0.5]
        },
    }
}
    
def sweep_model():
    torch.set_float32_matmul_precision('medium')
    """
    This function is called by wandb.agent(...) for each hyperparam setting.
    """
    run = wandb.init(project="GCRI-PAGTN")  # your W&B project
    config = wandb.config

    # Directory of your pre-featurized .pt files (change if needed).
    featurized_dir = "data/featurized/NP-KV-ISO-G-C-P-TRAIN"
    use_featurized = True

    # The CSV path is not used if we set use_featurized = True.
    csv_path = "data/NP-KV-ISO-G-C-P-TRAIN.csv"

    data_module = PagtnDataModuleSingleTask(
        csv_path=csv_path,
        batch_size=128,
        split_ratio=0.1,
        stratify=True,
        random_state=72,
        num_workers=8,
        featurizer_kwargs={"max_length": 5},
        use_featurized=use_featurized,
        featurized_dir=featurized_dir,
    )

    # Note: We grab step_size & gamma from the config
    model = PAGTNLightning(
        learning_rate=1e-3,
        step_size=700,
        gamma=config.get("gamma", 0.1),
        dropout=0.1,
        num_layers=config.get("num_layers", 6),
        num_heads=config.get("num_heads", 4),
        hidden_features=config.get("hidden_features", 768),
        output_node_features=config.get("hidden_features", 768),
    )

    checkpoint_callback = ModelCheckpoint(monitor='val_loss', save_top_k=1, mode='min')
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    wandb_logger = WandbLogger(experiment=run, log_model=False, save_dir='wandb_log')

    trainer = Trainer(
        devices="auto",
        accelerator="auto",
        max_epochs=1000,
        min_epochs=700,
        logger=wandb_logger,
        callbacks=[lr_monitor, checkpoint_callback],
        log_every_n_steps=300,
    )

    trainer.fit(model, datamodule=data_module)
    trainer.validate(model, datamodule=data_module, ckpt_path='best')
    run.finish()
    

if __name__ == "__main__":
    sweep_id = wandb.sweep(SWEEP_CONFIG, project="GCRI-PAGTN")
    wandb.agent(sweep_id, function=sweep_model, count=48)