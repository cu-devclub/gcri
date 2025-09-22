import wandb
import main  # imports train_model() from main.py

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

if __name__ == "__main__":
    sweep_id = wandb.sweep(SWEEP_CONFIG, project="GCRI-PAGTN")
    wandb.agent(sweep_id, function=main.train_model, count=48)