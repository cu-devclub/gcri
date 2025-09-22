# model.py
import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim.lr_scheduler import StepLR
from dgllife.model import PAGTNPredictor

def masked_weighted_mse_loss(pred, target, mask, weights):
    """
    Computes the weighted masked MSE loss.
      - pred, target: shape (B, n_tasks)
      - mask: shape (B, n_tasks); 1.0 if present, 0.0 if missing
      - weights: shape (n_tasks,)
    """
    mse = (pred - target) ** 2
    weighted_mse = mse * mask * weights
    sum_mse = weighted_mse.sum()
    sum_mask_weight = (mask * weights).sum()
    loss = sum_mse / (sum_mask_weight + 1e-8)
    return loss

def masked_mae_loss_per_task(pred, target, mask):
    """
    Computes per-task MAE, masking out the missing tasks.
      - Returns a tensor of shape (n_tasks,)
    """
    mae = torch.abs(pred - target)
    masked_mae = mae * mask
    sum_mae_per_task = masked_mae.sum(dim=0)
    sum_mask_per_task = mask.sum(dim=0)
    mae_per_task = sum_mae_per_task / (sum_mask_per_task + 1e-8)
    return mae_per_task

class PAGTNLightning(pl.LightningModule):
    def __init__(
        self,
        n_tasks=4,
        learning_rate=5e-4,
        step_size=10,
        gamma=0.1,
        num_layers=6,
        num_heads=4,
        hidden_features=768,
        output_node_features=768,
        dropout=0.2,
        task_weights=None,
        **kwargs
    ):
        """
        Multitask PAGTN LightningModule using DGL-Life’s PAGTNPredictor.
        
        Args:
            n_tasks (int): Number of tasks (e.g. 4 for 4 retention indices).
            learning_rate (float): Optimizer learning rate.
            step_size (int): Step size for LR scheduler.
            gamma (float): Multiplicative factor of LR decay.
            num_layers (int): Number of PAGTN layers.
            num_heads (int): Number of attention heads.
            hidden_features (int): Hidden node feature size.
            output_node_features (int): Output node feature size.
            dropout (float): Dropout probability.
            task_weights (list or None): List of weights for each task.
        """
        super().__init__()
        self.save_hyperparameters()

        # Use the same default feature dimensions as in your single-task module.
        number_atom_features = 94   # from PAGTNAtomFeaturizer output
        number_bond_features = 42   # from PAGTNEdgeFeaturizer output

        self.pagtn = PAGTNPredictor(
            node_in_feats=number_atom_features,
            node_out_feats=output_node_features,
            node_hid_feats=hidden_features,
            edge_feats=number_bond_features,
            depth=num_layers,
            nheads=num_heads,
            dropout=dropout,
            n_tasks=n_tasks,    # Here we set the number of tasks (e.g., 4)
            mode='sum'
        )
        self.lr = learning_rate
        self.step_size = step_size
        self.gamma = gamma
        self.n_tasks = n_tasks

        if task_weights is not None:
            self.register_buffer("task_weights", torch.tensor(task_weights, dtype=torch.float))
        else:
            self.register_buffer("task_weights", torch.ones(n_tasks, dtype=torch.float))

    def forward(self, X_batch):
        """
        Forward pass expects a batched DGLGraph. The DGL-Life predictor uses:
          - g.ndata['x'] for node features, and
          - g.edata['edge_attr'] for edge features.
        """
        node_feats = X_batch.ndata['x']
        edge_feats = X_batch.edata['edge_attr']
        preds = self.pagtn(X_batch, node_feats, edge_feats)
        # Expected shape: (B, n_tasks)
        return preds

    def training_step(self, batch, batch_idx):
        X_batch, y_batch, mask_batch = batch
        X_batch = X_batch.to(self.device)
        y_batch = y_batch.to(self.device)
        mask_batch = mask_batch.to(self.device)

        preds = self(X_batch)
        loss = masked_weighted_mse_loss(preds, y_batch, mask_batch, self.task_weights)
        mae_per_task = masked_mae_loss_per_task(preds, y_batch, mask_batch)
        mae_avg = mae_per_task.mean()

        self.log("train_loss", loss, on_step=True, on_epoch=True)
        for i in range(self.n_tasks):
            self.log(f"train_mae_task{i}", mae_per_task[i], on_step=True, on_epoch=True)
        self.log("train_mae_avg", mae_avg, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        X_batch, y_batch, mask_batch = batch
        X_batch = X_batch.to(self.device)
        y_batch = y_batch.to(self.device)
        mask_batch = mask_batch.to(self.device)

        preds = self(X_batch)
        loss = masked_weighted_mse_loss(preds, y_batch, mask_batch, self.task_weights)
        mae_per_task = masked_mae_loss_per_task(preds, y_batch, mask_batch)
        mae_avg = mae_per_task.mean()

        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        for i in range(self.n_tasks):
            self.log(f"val_mae_task{i}", mae_per_task[i], on_epoch=True, prog_bar=False)
        self.log("val_mae_avg", mae_avg, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.pagtn.parameters(), lr=self.lr)
        scheduler = StepLR(optimizer, step_size=self.step_size, gamma=self.gamma)
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch',
                'frequency': 1
            }
        }