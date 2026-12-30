#!/usr/bin/env python
"""PAGTN Lightning model for controlled single-endpoint experiments."""

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from dgllife.model import PAGTNPredictor
from torch.optim.lr_scheduler import StepLR


class PAGTNSingleTaskLightning(pl.LightningModule):
    def __init__(
        self,
        learning_rate=1e-3,
        step_size=70,
        gamma=0.5,
        num_layers=4,
        num_heads=4,
        hidden_features=1024,
        output_node_features=1024,
        dropout=0.1,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.pagtn = PAGTNPredictor(
            node_in_feats=94,
            node_out_feats=output_node_features,
            node_hid_feats=hidden_features,
            edge_feats=42,
            depth=num_layers,
            nheads=num_heads,
            dropout=dropout,
            n_tasks=1,
            mode="sum",
        )
        self.learning_rate = learning_rate
        self.step_size = step_size
        self.gamma = gamma

    def forward(self, graph):
        return self.pagtn(graph, graph.ndata["x"], graph.edata["edge_attr"]).flatten()

    @staticmethod
    def _unpack(batch):
        if len(batch) == 3:
            return batch
        graph, labels = batch
        return graph, labels, {}

    def training_step(self, batch, batch_idx):
        graph, labels, _ = self._unpack(batch)
        predictions = self(graph)
        loss = F.mse_loss(predictions, labels)
        self.log("train_loss", loss, on_step=False, on_epoch=True,
                 batch_size=labels.numel())
        return loss

    def validation_step(self, batch, batch_idx):
        graph, labels, _ = self._unpack(batch)
        predictions = self(graph)
        mse = F.mse_loss(predictions, labels)
        mae = F.l1_loss(predictions, labels)
        # With batch_size supplied, Lightning's epoch reduction is the exact
        # sample-weighted mean even when the last batch is smaller.
        self.log("val_loss", mse, on_step=False, on_epoch=True, prog_bar=True,
                 batch_size=labels.numel())
        self.log("val_mae", mae, on_step=False, on_epoch=True, prog_bar=True,
                 batch_size=labels.numel())
        self.log("val_count", float(labels.numel()), on_step=False, on_epoch=True,
                 reduce_fx="sum", batch_size=1)
        return {"val_loss": mse, "val_mae": mae}

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        graph, labels, metadata = self._unpack(batch)
        predictions = self(graph)
        result = {
            "y_true": labels.detach(),
            "y_pred": predictions.detach(),
            "mask": torch.ones_like(labels),
        }
        if isinstance(metadata, dict):
            result.update(metadata)
        return result

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        scheduler = StepLR(optimizer, step_size=self.step_size, gamma=self.gamma)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch", "frequency": 1},
        }
