import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from dgllife.model import PAGTNPredictor
from torch.optim.lr_scheduler import StepLR
# DGL-Life's featurizers.
from dgllife.utils import (
    smiles_to_complete_graph,
    PAGTNAtomFeaturizer,
    PAGTNEdgeFeaturizer
)


class PAGTNLightning(pl.LightningModule):
    def __init__(
        self,
        learning_rate=1e-3,
        step_size=100,       # for StepLR
        gamma=0.1,          # for StepLR
        num_layers=6,
        num_heads=4,
        hidden_features=768,
        output_node_features=768,
        dropout=0.1,
        **kwargs
    ):
        """
        Single-task PAGTN model with StepLR scheduling.

        Args:
            learning_rate (float): Adam LR.
            step_size (int): Step size for StepLR.
            gamma (float): Decay factor for StepLR.
            num_layers (int): PAGTN depth.
            num_heads (int): Number of attention heads.
            hidden_features (int): Hidden dimension.
            output_node_features (int): Output node dimension.
            dropout (float): Dropout probability.
        """
        super().__init__()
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
            n_tasks=1,
            mode='sum'  # pooling at the end
        )
        self.lr = learning_rate
        self.step_size = step_size
        self.gamma = gamma

    def forward(self, g):
        node_feats = g.ndata['x']
        edge_feats = g.edata['edge_attr']
        return self.pagtn(g, node_feats, edge_feats)

    def training_step(self, batch, batch_idx):
        g, y = batch
        g = g.to(self.device)
        y = y.to(self.device)

        preds = self(g).flatten()
        loss = F.mse_loss(preds, y)
        mae = F.l1_loss(preds, y)

        self.log("train_loss", loss, on_step=True, on_epoch=True)
        self.log("train_mae", mae, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        g, y = batch
        g = g.to(self.device)
        y = y.to(self.device)

        preds = self(g).flatten()
        loss = F.mse_loss(preds, y)
        mae = F.l1_loss(preds, y)

        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log("val_mae", mae, on_epoch=True, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.pagtn.parameters(), lr=self.lr)
        scheduler = StepLR(optimizer, step_size=self.step_size, gamma=self.gamma)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",  # step every epoch
                "frequency": 1,
            },
        }
    
    def predict_from_smiles(self, smiles):
        g = smiles_to_complete_graph(
            smiles=smiles,
            add_self_loop=True,
            node_featurizer=PAGTNAtomFeaturizer(atom_data_field='x'),
            edge_featurizer=PAGTNEdgeFeaturizer(bond_data_field='edge_attr', max_length=5)
            )
        g = g.to(self.device)
        return self(g).item() 