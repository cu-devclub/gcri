import wandb
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
import wandb
from datamodule import PagtnDataModuleMTL
from model import PAGTNLightning

SWEEP_CONFIG = {
    "method": "grid",
    "metric": {
        "name": "val_mae_avg",  # Metric to optimize from the logs
        "goal": "minimize"
    },
    "parameters": {

        "num_layers": {
            "values": [4, 6]
        },
        "num_heads": {
            "values": [3, 4, 5]
        },
    }
}
    
def sweep_model():
    torch.set_float32_matmul_precision('medium')
    """
    This function is called by wandb.agent(...) for each hyperparam setting.
    """
    run = wandb.init(project="GCRI-PAGTN-MTL")  
    config = wandb.config

    # Directory of your pre-featurized .pt files (change if needed).
    featurized_dir = "data/featurized/ALL-KVVAN-ISORAMP-G-C-P-TRAIN"
    use_featurized = True

    # The CSV path is not used if we set use_featurized = True.
    csv_path = None

    data_module = PagtnDataModuleMTL(
        csv_path=csv_path,
        batch_size=12,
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
        n_tasks=4,
        learning_rate=5e-4,
        dropout=0.1,
        num_layers=config.get("num_layers", 4),
        num_heads=config.get("num_heads", 4),
        hidden_features=768,
        output_node_features=768,
        gamma=0.1,
        step_size=70,
        task_weights=[4, 5, 1, 5]
    )

    checkpoint_callback = ModelCheckpoint(monitor='val_loss', save_top_k=1, mode='min')
    lr_monitor = LearningRateMonitor(logging_interval='epoch')
    wandb_logger = WandbLogger(experiment=run, log_model=False, save_dir='wandb_log')

    trainer = Trainer(
        devices="auto",
        accelerator="auto",
        max_epochs=100,
        min_epochs=70,
        logger=wandb_logger,
        callbacks=[lr_monitor, checkpoint_callback],
        log_every_n_steps=500,
    )

    trainer.fit(model, datamodule=data_module)
    trainer.validate(model, datamodule=data_module, ckpt_path='best')
    run.finish()
    

if __name__ == "__main__":
    sweep_id = wandb.sweep(SWEEP_CONFIG, project="GCRI-PAGTN-MTL")
    wandb.agent(sweep_id, function=sweep_model, count=6)
    
#Phichaphop Raqsaboon