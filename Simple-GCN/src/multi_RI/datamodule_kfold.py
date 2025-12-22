import os
import pandas as pd
import pytorch_lightning as pl
from torch_geometric.loader import DataLoader
from datamodule import MTL_MoleculeDataset

class SimpleGCNDataModuleKFold(pl.LightningDataModule):
    def __init__(self, df: pd.DataFrame, folds, fold_idx: int, batch_size: int, num_workers: int, data_dir: str):
        super().__init__()
        self.df = df.reset_index(drop=True)
        self.folds = folds
        self.fold_idx = fold_idx
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.data_dir = data_dir

    def setup(self, stage=None):
        f = self.folds[self.fold_idx]
        train_df = self.df.iloc[f['train_idx']]
        val_df = self.df.iloc[f['val_idx']]

        self.train_dataset = MTL_MoleculeDataset(root=os.path.join(self.data_dir, f'fold{self.fold_idx}_train'), data_df=train_df)
        self.val_dataset   = MTL_MoleculeDataset(root=os.path.join(self.data_dir, f'fold{self.fold_idx}_val'), data_df=val_df)

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, num_workers=self.num_workers)