# model.py - MTL PAGTN with identity-compatible batches and correct epoch-level validation MAE
import torch
import pytorch_lightning as pl
from torch.optim.lr_scheduler import StepLR
from dgllife.model import PAGTNPredictor


def masked_weighted_mse_loss(pred, target, mask, weights):
    mse = (pred - target) ** 2
    weighted_mse = mse * mask * weights
    sum_mse = weighted_mse.sum()
    sum_mask_weight = (mask * weights).sum()
    loss = sum_mse / (sum_mask_weight + 1e-8)
    return loss


def masked_mae_loss_per_task(pred, target, mask):
    mae = torch.abs(pred - target)
    masked_mae = mae * mask
    sum_mae_per_task = masked_mae.sum(dim=0)
    sum_mask_per_task = mask.sum(dim=0)
    mae_per_task = sum_mae_per_task / (sum_mask_per_task + 1e-8)
    return mae_per_task


class PAGTNLightning(pl.LightningModule):
    def __init__(
        self,
        *,
        n_tasks,
        learning_rate,
        step_size,
        gamma,
        num_layers,
        num_heads,
        hidden_features,
        output_node_features,
        dropout,
        task_weights,
        log_train_task_metrics=True,
    ):
        super().__init__()
        if isinstance(n_tasks, bool) or not isinstance(n_tasks, int) or n_tasks < 1:
            raise ValueError(f"n_tasks must be a positive integer, got {n_tasks!r}")
        self.save_hyperparameters()

        number_atom_features = 94
        number_bond_features = 42

        self.pagtn = PAGTNPredictor(
            node_in_feats=number_atom_features,
            node_out_feats=output_node_features,
            node_hid_feats=hidden_features,
            edge_feats=number_bond_features,
            depth=num_layers,
            nheads=num_heads,
            dropout=dropout,
            n_tasks=n_tasks,
            mode="sum",
        )

        self.lr = learning_rate
        self.step_size = step_size
        self.gamma = gamma
        self.n_tasks = n_tasks
        self.log_train_task_metrics = log_train_task_metrics

        if task_weights is not None:
            weights = torch.as_tensor(task_weights, dtype=torch.float32)
            if weights.ndim != 1 or weights.numel() != n_tasks:
                raise ValueError(
                    f"task_weights must contain exactly {n_tasks} values, "
                    f"got shape {tuple(weights.shape)}"
                )
            self.register_buffer("task_weights", weights)
        else:
            self.register_buffer("task_weights", torch.ones(n_tasks, dtype=torch.float32))

        # Epoch-level accumulators avoid the sparse-task batch-averaging problem.
        self._val_abs_sum = None
        self._val_count = None
        self._val_loss_num = None
        self._val_loss_den = None

    def forward(self, X_batch):
        node_feats = X_batch.ndata["x"]
        edge_feats = X_batch.edata["edge_attr"]
        return self.pagtn(X_batch, node_feats, edge_feats)

    def _unpack_batch(self, batch):
        if len(batch) == 4:
            X_batch, y_batch, mask_batch, meta_batch = batch
        else:
            X_batch, y_batch, mask_batch = batch
            meta_batch = {}
        return X_batch, y_batch, mask_batch, meta_batch

    def _validate_task_dimensions(self, preds, targets, masks):
        expected = (targets.shape[0], self.n_tasks)
        observed = {
            "predictions": tuple(preds.shape),
            "targets": tuple(targets.shape),
            "masks": tuple(masks.shape),
        }
        if any(shape != expected for shape in observed.values()):
            raise ValueError(
                f"Expected predictions, targets, and masks to have shape {expected}; "
                f"observed {observed}"
            )

    def training_step(self, batch, batch_idx):
        X_batch, y_batch, mask_batch, _ = self._unpack_batch(batch)
        X_batch = X_batch.to(self.device)
        y_batch = y_batch.to(self.device)
        mask_batch = mask_batch.to(self.device)

        preds = self(X_batch)
        self._validate_task_dimensions(preds, y_batch, mask_batch)
        loss = masked_weighted_mse_loss(preds, y_batch, mask_batch, self.task_weights)
        batch_size = int(y_batch.shape[0])
        self.log(
            "train_loss",
            loss,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        if self.log_train_task_metrics:
            mae_per_task = masked_mae_loss_per_task(preds, y_batch, mask_batch)
            for i in range(self.n_tasks):
                self.log(
                    f"train_mae_task{i}",
                    mae_per_task[i],
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )
            self.log(
                "train_mae_avg",
                mae_per_task.mean(),
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
        return loss

    def on_validation_epoch_start(self):
        self._val_abs_sum = torch.zeros(self.n_tasks, device=self.device)
        self._val_count = torch.zeros(self.n_tasks, device=self.device)
        self._val_loss_num = torch.tensor(0.0, device=self.device)
        self._val_loss_den = torch.tensor(0.0, device=self.device)

    def validation_step(self, batch, batch_idx):
        X_batch, y_batch, mask_batch, _ = self._unpack_batch(batch)
        X_batch = X_batch.to(self.device)
        y_batch = y_batch.to(self.device)
        mask_batch = mask_batch.to(self.device)

        preds = self(X_batch)
        self._validate_task_dimensions(preds, y_batch, mask_batch)

        abs_err = torch.abs(preds - y_batch) * mask_batch
        self._val_abs_sum += abs_err.sum(dim=0)
        self._val_count += mask_batch.sum(dim=0)

        mse = (preds - y_batch) ** 2
        self._val_loss_num += (mse * mask_batch * self.task_weights).sum()
        self._val_loss_den += (mask_batch * self.task_weights).sum()

        # Return per-batch loss for progress only; not used for Table 2.
        loss = masked_weighted_mse_loss(preds, y_batch, mask_batch, self.task_weights)
        return loss

    def on_validation_epoch_end(self):
        mae_per_task = self._val_abs_sum / (self._val_count + 1e-8)

        # Average only over tasks that actually have labels in this validation epoch.
        valid_tasks = self._val_count > 0
        if valid_tasks.any():
            mae_avg = mae_per_task[valid_tasks].mean()
        else:
            mae_avg = torch.tensor(0.0, device=self.device)

        val_loss = self._val_loss_num / (self._val_loss_den + 1e-8)

        self.log("val_loss", val_loss, on_epoch=True, prog_bar=True, sync_dist=False)
        for i in range(self.n_tasks):
            self.log(f"val_mae_task{i}", mae_per_task[i], on_epoch=True, prog_bar=False, sync_dist=False)
            self.log(f"val_count_task{i}", self._val_count[i], on_epoch=True, prog_bar=False, sync_dist=False)
        self.log("val_mae_avg", mae_avg, on_epoch=True, prog_bar=True, sync_dist=False)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        X_batch, y_batch, mask_batch, meta_batch = self._unpack_batch(batch)
        X_batch = X_batch.to(self.device)
        y_batch = y_batch.to(self.device)
        mask_batch = mask_batch.to(self.device)

        preds = self(X_batch)
        self._validate_task_dimensions(preds, y_batch, mask_batch)

        out = {
            "y_true": y_batch.detach(),
            "y_pred": preds.detach(),
            "mask": mask_batch.detach(),
        }
        if isinstance(meta_batch, dict):
            out.update(meta_batch)
        return out

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.pagtn.parameters(), lr=self.lr)
        scheduler = StepLR(optimizer, step_size=self.step_size, gamma=self.gamma)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
                "frequency": 1,
            },
        }
