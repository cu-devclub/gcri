# data_module_kfold_single.py

import os
import pytorch_lightning as pl
from torch_geometric.loader import DataLoader
from torch_geometric.data import Dataset
from torch_geometric.utils import from_smiles
import torch


# ============================================================
#          DATASET WITH GLOBAL INDEX MAPPING (FIXED)
# ============================================================
class SingleTaskDataset(Dataset):
    def __init__(self, root, df, indices, target_col="ri"):
        """
        df         : full DataFrame
        indices    : GLOBAL indices for this fold
        root       : directory containing processed/
        """
        self.df = df
        self.global_indices = list(indices)         # ✔ FIXED
        self.target_col = target_col

        super().__init__(root)

    @property
    def processed_file_names(self):
        # Only files for the required global indices
        return [f"data_{i}.pt" for i in self.global_indices]

    def process(self):
        """
        Creates .pt files ONLY for this fold.
        If file exists, it is NOT recreated.
        """
        os.makedirs(self.processed_dir, exist_ok=True)

        for global_idx in self.global_indices:
            out_path = os.path.join(self.processed_dir, f"data_{global_idx}.pt")

            # skip reprocessing if already done
            if os.path.exists(out_path):
                continue

            row = self.df.iloc[global_idx]
            data = from_smiles(row["smiles"])

            y = torch.tensor([row[self.target_col]], dtype=torch.float)
            data.y = y

            torch.save(data, out_path)

    def len(self):
        return len(self.global_indices)             # ✔ FIXED

    def get(self, idx):
        """
        idx is LOCAL (0..len-1)
        Convert to GLOBAL index → load correct data file.
        """
        true_idx = self.global_indices[idx]         # ✔ FIXED
        return torch.load(os.path.join(self.processed_dir, f"data_{true_idx}.pt"))


# ============================================================
#                   K-FOLD DATAMODULE (FIXED)
# ============================================================
class SingleTaskDataModuleKFold(pl.LightningDataModule):
    def __init__(self, df, folds, fold_idx, batch_size, num_workers, data_dir, target_col="ri"):
        super().__init__()
        self.df = df
        self.folds = folds
        self.fold_idx = fold_idx
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.data_dir = data_dir
        self.target_col = target_col

    def setup(self, stage=None):
        fold = self.folds[self.fold_idx]

        train_idx = fold["train_idx"]
        val_idx = fold["val_idx"]

        # Directories for this fold
        train_dir = os.path.join(self.data_dir, f"fold{self.fold_idx}_train_single")
        val_dir   = os.path.join(self.data_dir, f"fold{self.fold_idx}_val_single")

        self.train_dataset = SingleTaskDataset(
            train_dir, self.df, train_idx, self.target_col
        )
        self.val_dataset = SingleTaskDataset(
            val_dir, self.df, val_idx, self.target_col
        )

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            shuffle=False,
        )
