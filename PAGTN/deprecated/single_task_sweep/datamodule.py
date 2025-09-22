import os
import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
import dgl
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# DGL-Life’s featurizers.
from dgllife.utils import (
    smiles_to_complete_graph,
    PAGTNAtomFeaturizer,
    PAGTNEdgeFeaturizer
)

class PagtnDatasetWrapperSingleTask(Dataset):
    """
    A thin wrapper for a list of (graph, label) tuples.
    Returns (DGLGraph, y_scalar).
    """
    def __init__(self, graphs, labels):
        self.graphs = graphs
        self.labels = labels

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.labels[idx]

class PagtnDataModule(pl.LightningDataModule):
    def __init__(
        self,
        csv_path,
        batch_size=32,
        split_ratio=0.2,
        stratify=True,
        random_state=42,
        num_workers=1,
        featurizer_kwargs=None,
        use_featurized=False,      # New flag: use pre-featurized files
        featurized_dir=None,       # Directory with pre-featurized .pt files
    ):
        """
        Args:
            csv_path (str): Path to a CSV file with [smiles, ri, stratify_group]
                            OR can be ignored if use_featurized=True.
            batch_size (int): Batch size.
            split_ratio (float): Fraction of data used for validation.
            random_state (int): Random seed for splitting.
            stratify (bool): Whether to use stratify_group column for splitting.
            num_workers (int): Number of workers in DataLoader.
            featurizer_kwargs (dict): kwargs for the DGL featurizer (e.g. {"max_length": 5}).
            use_featurized (bool): If True, load from featurized .pt files in featurized_dir.
            featurized_dir (str): Directory containing .pt files with keys 'graph', 'ri', 'stratify_group'.
        """
        super().__init__()
        self.csv_path = csv_path
        self.batch_size = batch_size
        self.split_ratio = split_ratio
        self.random_state = random_state
        self.featurizer_kwargs = featurizer_kwargs if featurizer_kwargs is not None else {"max_length": 5}
        self.stratify = stratify
        self.num_workers = num_workers
        self.use_featurized = use_featurized
        self.featurized_dir = featurized_dir
        
        self.train_dataset = None
        self.val_dataset = None

    def setup(self, stage=None):
        if self.use_featurized:
            # --- Load precomputed graphs from .pt files ---
            if not self.featurized_dir or not os.path.exists(self.featurized_dir):
                raise ValueError("When use_featurized is True, a valid featurized_dir must be provided.")

            records = []
            for root, _, files in os.walk(self.featurized_dir):
                for file in files:
                    if file.endswith('.pt'):
                        file_path = os.path.join(root, file)
                        try:
                            data = torch.load(file_path)
                        except Exception as e:
                            print(f"Error loading {file_path}: {e}")
                            continue
                        if not all(k in data for k in ['graph', 'ri', 'stratify_group']):
                            print(f"File {file_path} missing 'graph', 'ri', or 'stratify_group'. Skipping.")
                            continue
                        records.append({
                            "file_path": file_path,
                            "ri": data["ri"],
                            "stratify_group": data["stratify_group"]
                        })

            if not records:
                raise ValueError(f"No valid featurized data found in {self.featurized_dir}.")

            data_df = pd.DataFrame(records)
            train_df, val_df = train_test_split(
                data_df,
                test_size=self.split_ratio,
                random_state=self.random_state,
                stratify=data_df['stratify_group'] if self.stratify else None
            )

            # Train
            train_graphs = []
            train_labels = []
            for _, row in train_df.iterrows():
                data = torch.load(row['file_path'])
                train_graphs.append(data["graph"])
                train_labels.append(data["ri"])
            train_labels = np.array(train_labels, dtype=np.float32)
            self.train_dataset = PagtnDatasetWrapperSingleTask(train_graphs, train_labels)

            # Val
            val_graphs = []
            val_labels = []
            for _, row in val_df.iterrows():
                data = torch.load(row['file_path'])
                val_graphs.append(data["graph"])
                val_labels.append(data["ri"])
            val_labels = np.array(val_labels, dtype=np.float32)
            self.val_dataset = PagtnDatasetWrapperSingleTask(val_graphs, val_labels)

        else:
            # --- On-the-fly featurization from CSV ---
            data_df = pd.read_csv(self.csv_path)
            required_columns = {"smiles", "ri", "stratify_group"}
            if not required_columns.issubset(data_df.columns):
                raise ValueError(f"CSV must contain columns: {required_columns}")

            train_df, val_df = train_test_split(
                data_df,
                test_size=self.split_ratio,
                random_state=self.random_state,
                stratify=data_df['stratify_group'] if self.stratify else None
            )
            
            atom_featurizer = PAGTNAtomFeaturizer(atom_data_field='x')
            edge_featurizer = PAGTNEdgeFeaturizer(bond_data_field='edge_attr', **self.featurizer_kwargs)

            # Train
            train_smiles = train_df['smiles'].tolist()
            train_y = train_df['ri'].tolist()
            train_graphs = [
                smiles_to_complete_graph(
                    s,
                    add_self_loop=True,
                    node_featurizer=atom_featurizer,
                    edge_featurizer=edge_featurizer
                ) for s in train_smiles
            ]
            train_labels = np.array(train_y, dtype=np.float32)
            self.train_dataset = PagtnDatasetWrapperSingleTask(train_graphs, train_labels)

            # Val
            val_smiles = val_df['smiles'].tolist()
            val_y = val_df['ri'].tolist()
            val_graphs = [
                smiles_to_complete_graph(
                    s,
                    add_self_loop=True,
                    node_featurizer=atom_featurizer,
                    edge_featurizer=edge_featurizer
                ) for s in val_smiles
            ]
            val_labels = np.array(val_y, dtype=np.float32)
            self.val_dataset = PagtnDatasetWrapperSingleTask(val_graphs, val_labels)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self._collate_fn,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self._collate_fn,
            num_workers=self.num_workers,
            pin_memory=True
        )

    def _collate_fn(self, batch):
        """
        Collate a list of (DGLGraph, y_scalar) into a batched DGLGraph + Tensor.
        """
        graphs = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        batched_graph = dgl.batch(graphs)
        labels_tensor = torch.tensor(labels, dtype=torch.float32)
        return batched_graph, labels_tensor