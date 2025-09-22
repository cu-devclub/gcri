# datamodule.py (revised)
import os
import numpy as np
import pandas as pd
import torch
import pytorch_lightning as pl
import dgl
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from dgllife.utils import (
    smiles_to_complete_graph,
    PAGTNAtomFeaturizer,
    PAGTNEdgeFeaturizer
)

class PagtnDatasetMTL(Dataset):
    """
    A wrapper for a list of (graph, label_vector, mask_vector) tuples.
    """
    def __init__(self, graphs, labels, masks):
        self.graphs = graphs
        self.labels = labels
        self.masks = masks

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.labels[idx], self.masks[idx]


# Updated PagtnDataModuleMTL for cross fold validation

class PagtnDataModuleMTL(pl.LightningDataModule):
    def __init__(
        self,
        csv_path=None,
        batch_size=32,
        split_ratio=0.2,
        stratify=True,
        random_state=42,
        featurizer_kwargs=None,
        num_workers=0,
        use_featurized=False,
        featurized_dir=None,
        # NEW:
        split_cache_path=None,   # path to splits.json from splits.py
        fold_idx=None            # which fold to use (0..K-1); if None, fallback to split_ratio
    ):
        super().__init__()
        self.csv_path = csv_path
        self.batch_size = batch_size
        self.split_ratio = split_ratio
        self.stratify = stratify
        self.random_state = random_state
        self.featurizer_kwargs = featurizer_kwargs if featurizer_kwargs is not None else {"max_length": 5}
        self.num_workers = num_workers
        self.use_featurized = use_featurized
        self.featurized_dir = featurized_dir

        # NEW:
        self.split_cache_path = split_cache_path
        self.fold_idx = fold_idx

        self.train_dataset = None
        self.val_dataset = None
        self._records_df = None  # keep the index aligned with splits

    def setup(self, stage=None):
        if self.use_featurized:
            # ======= Option 1: Pre-featurized .pt files as K Cross fold =======
            if not self.featurized_dir or not os.path.exists(self.featurized_dir):
                raise ValueError("When use_featurized is True, provide a valid featurized_dir.")

            # Build the index (aligned to what splits.py uses)
            records = []
            for root, _, files in os.walk(self.featurized_dir):
                for file in files:
                    if file.endswith('.pt'):
                        file_path = os.path.join(root, file)
                        try:
                            data = torch.load(file_path, map_location="cpu")
                        except Exception as e:
                            print(f"Error loading {file_path}: {e}")
                            continue
                        required = ["graph", "labels", "masks", "smiles", "stratify_group"]
                        if not all(k in data for k in required):
                            print(f"{file_path} missing keys {required}. Skipping.")
                            continue
                        records.append({
                            "file_path": file_path,
                            "stratify_group": data["stratify_group"],
                        })
            if not records:
                raise ValueError(f"No valid .pt files found in {self.featurized_dir}.")
            self._records_df = pd.DataFrame(records)

            # If fixed folds are provided, use them; otherwise fall back to random split_ratio
            if self.split_cache_path and self.fold_idx is not None:
                import json
                with open(self.split_cache_path, "r", encoding="utf-8") as f:
                    split_payload = json.load(f)
                folds = split_payload["folds"]
                if not (0 <= self.fold_idx < len(folds)):
                    raise ValueError(f"fold_idx {self.fold_idx} out of range (0..{len(folds)-1})")
                tr_idx = folds[self.fold_idx]["train_idx"]
                va_idx = folds[self.fold_idx]["val_idx"]

                train_df = self._records_df.iloc[tr_idx].reset_index(drop=True)
                val_df   = self._records_df.iloc[va_idx].reset_index(drop=True)
            else:
                # Backward-compatible behavior
                from sklearn.model_selection import train_test_split
                df = self._records_df
                train_df, val_df = train_test_split(
                    df,
                    test_size=self.split_ratio,
                    random_state=self.random_state,
                    stratify=df['stratify_group'] if self.stratify else None
                )

            # Build train dataset
            train_graphs, train_labels, train_masks = [], [], []
            for _, row in train_df.iterrows():
                d = torch.load(row["file_path"], map_location="cpu")
                train_graphs.append(d["graph"])
                train_labels.append(d["labels"])
                train_masks.append(d["masks"])

            self.train_dataset = PagtnDatasetMTL(
                train_graphs,
                torch.stack(train_labels, dim=0),
                torch.stack(train_masks, dim=0)
            )

            # Build val dataset
            val_graphs, val_labels, val_masks = [], [], []
            for _, row in val_df.iterrows():
                d = torch.load(row["file_path"], map_location="cpu")
                val_graphs.append(d["graph"])
                val_labels.append(d["labels"])
                val_masks.append(d["masks"])

            self.val_dataset = PagtnDatasetMTL(
                val_graphs,
                torch.stack(val_labels, dim=0),
                torch.stack(val_masks, dim=0)
            )

        else:
            # ======= Option 2: On-the-fly featurization =======
            if not self.csv_path or not os.path.exists(self.csv_path):
                raise ValueError(
                    "When use_featurized=False, you must provide a valid csv_path."
                )
            data_df = pd.read_csv(self.csv_path)
            required_cols = {
                "smiles", "NP-KV_value", "NP-KV",
                "P-KV_value", "P-KV",
                "NP-VAN_value", "NP-VAN",
                "P-VAN_value", "P-VAN",
                "stratify_group"
            }
            if not required_cols.issubset(data_df.columns):
                raise ValueError(f"CSV must contain columns {required_cols}.")

            train_df, val_df = train_test_split(
                data_df,
                test_size=self.split_ratio,
                random_state=self.random_state,
                stratify=data_df['stratify_group'] if self.stratify else None
            )

            atom_featurizer = PAGTNAtomFeaturizer(atom_data_field='x')
            edge_featurizer = PAGTNEdgeFeaturizer(
                bond_data_field='edge_attr',
                **self.featurizer_kwargs
            )

            def process_df(df):
                graphs, labels, masks = [], [], []
                for _, row in df.iterrows():
                    s = row['smiles']
                    g = smiles_to_complete_graph(
                        s, add_self_loop=True,
                        node_featurizer=atom_featurizer,
                        edge_featurizer=edge_featurizer
                    )
                    # label vector
                    l_np_kv = row['NP-KV_value'] if not pd.isna(row['NP-KV_value']) else 0.0
                    l_p_kv  = row['P-KV_value']  if not pd.isna(row['P-KV_value'])  else 0.0
                    l_np_van= row['NP-VAN_value']if not pd.isna(row['NP-VAN_value']) else 0.0
                    l_p_van = row['P-VAN_value'] if not pd.isna(row['P-VAN_value'])  else 0.0
                    label_vec = [l_np_kv, l_p_kv, l_np_van, l_p_van]
                    # mask vector
                    m_np_kv = float(row['NP-KV']) if not pd.isna(row['NP-KV']) else 0.0
                    m_p_kv  = float(row['P-KV'])  if not pd.isna(row['P-KV'])  else 0.0
                    m_np_van= float(row['NP-VAN'])if not pd.isna(row['NP-VAN'])else 0.0
                    m_p_van = float(row['P-VAN']) if not pd.isna(row['P-VAN']) else 0.0
                    mask_vec = [m_np_kv, m_p_kv, m_np_van, m_p_van]

                    graphs.append(g)
                    labels.append(label_vec)
                    masks.append(mask_vec)

                labels = torch.tensor(labels, dtype=torch.float32)
                masks = torch.tensor(masks, dtype=torch.float32)
                return graphs, labels, masks

            train_graphs, train_labels, train_masks = process_df(train_df)
            val_graphs, val_labels, val_masks = process_df(val_df)

            self.train_dataset = PagtnDatasetMTL(train_graphs, train_labels, train_masks)
            self.val_dataset = PagtnDatasetMTL(val_graphs, val_labels, val_masks)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self._collate_fn,
            num_workers=self.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self._collate_fn,
            num_workers=self.num_workers,
        )

    def _collate_fn(self, batch):
        """
        Collate a list of (graph, label_vector, mask_vector) into:
          - batched DGLGraph,
          - (B, 4) tensor of labels,
          - (B, 4) tensor of masks.
        """
        graphs = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        masks = [item[2] for item in batch]

        batched_graph = dgl.batch(graphs)
        labels_tensor = torch.stack(labels, dim=0)  # shape (B, 4)
        masks_tensor = torch.stack(masks, dim=0)    # shape (B, 4)
        return batched_graph, labels_tensor, masks_tensor


# class PagtnDataModuleMTL(pl.LightningDataModule):
#     def __init__(
#         self,
#         csv_path=None,
#         batch_size=32,
#         split_ratio=0.2,
#         stratify=True,
#         random_state=42,
#         featurizer_kwargs=None,
#         num_workers=0,
#         use_featurized=False,
#         featurized_dir=None
#     ):
#         """
#         Args:
#             csv_path (str): Path to a CSV (only used if use_featurized=False).
#             batch_size (int): Batch size.
#             split_ratio (float): Fraction of data used for validation.
#             stratify (bool): Whether to stratify splits by 'stratify_group'.
#             random_state (int): Random seed.
#             featurizer_kwargs (dict): Optional keyword args for edge featurizer.
#             num_workers (int): Dataloader workers.
#             use_featurized (bool): If True, load from .pt files in featurized_dir.
#             featurized_dir (str): Directory containing the .pt files.
#         """
#         super().__init__()
#         self.csv_path = csv_path
#         self.batch_size = batch_size
#         self.split_ratio = split_ratio
#         self.stratify = stratify
#         self.random_state = random_state
#         self.featurizer_kwargs = featurizer_kwargs if featurizer_kwargs is not None else {"max_length": 5}
#         self.num_workers = num_workers
#         self.use_featurized = use_featurized
#         self.featurized_dir = featurized_dir

#         self.train_dataset = None
#         self.val_dataset = None

#     def setup(self, stage=None):
#         if self.use_featurized:
#             # ======= Option 1: Pre-featurized .pt files =======
#             if not self.featurized_dir or not os.path.exists(self.featurized_dir):
#                 raise ValueError(
#                     "When use_featurized is True, you must provide a valid featurized_dir."
#                 )
#             # Collect all .pt files
#             records = []
#             for root, _, files in os.walk(self.featurized_dir):
#                 for file in files:
#                     if file.endswith('.pt'):
#                         file_path = os.path.join(root, file)
#                         try:
#                             data = torch.load(file_path)
#                         except Exception as e:
#                             print(f"Error loading {file_path}: {e}")
#                             continue
#                         required_keys = ["graph", "labels", "masks", "smiles", "stratify_group"]
#                         if not all(k in data for k in required_keys):
#                             print(f"{file_path} missing required keys {required_keys}. Skipping.")
#                             continue
#                         records.append({
#                             "file_path": file_path,
#                             "stratify_group": data["stratify_group"],
#                         })
#             if not records:
#                 raise ValueError(f"No valid .pt files found in {self.featurized_dir}.")

#             df = pd.DataFrame(records)
#             # Train/val split
#             train_df, val_df = train_test_split(
#                 df,
#                 test_size=self.split_ratio,
#                 random_state=self.random_state,
#                 stratify=df['stratify_group'] if self.stratify else None
#             )

#             # Build train dataset
#             train_graphs = []
#             train_labels = []
#             train_masks = []
#             for _, row in train_df.iterrows():
#                 d = torch.load(row["file_path"])
#                 train_graphs.append(d["graph"])
#                 train_labels.append(d["labels"])
#                 train_masks.append(d["masks"])

#             self.train_dataset = PagtnDatasetMTL(
#                 train_graphs,
#                 torch.stack(train_labels, dim=0),  # shape (n, 4)
#                 torch.stack(train_masks, dim=0)    # shape (n, 4)
#             )

#             # Build val dataset
#             val_graphs = []
#             val_labels = []
#             val_masks = []
#             for _, row in val_df.iterrows():
#                 d = torch.load(row["file_path"])
#                 val_graphs.append(d["graph"])
#                 val_labels.append(d["labels"])
#                 val_masks.append(d["masks"])

#             self.val_dataset = PagtnDatasetMTL(
#                 val_graphs,
#                 torch.stack(val_labels, dim=0),
#                 torch.stack(val_masks, dim=0)
#             )

#         else:
#             # ======= Option 2: On-the-fly featurization =======
#             if not self.csv_path or not os.path.exists(self.csv_path):
#                 raise ValueError(
#                     "When use_featurized=False, you must provide a valid csv_path."
#                 )
#             data_df = pd.read_csv(self.csv_path)
#             required_cols = {
#                 "smiles", "NP-KV_value", "NP-KV",
#                 "P-KV_value", "P-KV",
#                 "NP-VAN_value", "NP-VAN",
#                 "P-VAN_value", "P-VAN",
#                 "stratify_group"
#             }
#             if not required_cols.issubset(data_df.columns):
#                 raise ValueError(f"CSV must contain columns {required_cols}.")

#             train_df, val_df = train_test_split(
#                 data_df,
#                 test_size=self.split_ratio,
#                 random_state=self.random_state,
#                 stratify=data_df['stratify_group'] if self.stratify else None
#             )

#             atom_featurizer = PAGTNAtomFeaturizer(atom_data_field='x')
#             edge_featurizer = PAGTNEdgeFeaturizer(
#                 bond_data_field='edge_attr',
#                 **self.featurizer_kwargs
#             )

#             def process_df(df):
#                 graphs, labels, masks = [], [], []
#                 for _, row in df.iterrows():
#                     s = row['smiles']
#                     g = smiles_to_complete_graph(
#                         s, add_self_loop=True,
#                         node_featurizer=atom_featurizer,
#                         edge_featurizer=edge_featurizer
#                     )
#                     # label vector
#                     l_np_kv = row['NP-KV_value'] if not pd.isna(row['NP-KV_value']) else 0.0
#                     l_p_kv  = row['P-KV_value']  if not pd.isna(row['P-KV_value'])  else 0.0
#                     l_np_van= row['NP-VAN_value']if not pd.isna(row['NP-VAN_value']) else 0.0
#                     l_p_van = row['P-VAN_value'] if not pd.isna(row['P-VAN_value'])  else 0.0
#                     label_vec = [l_np_kv, l_p_kv, l_np_van, l_p_van]
#                     # mask vector
#                     m_np_kv = float(row['NP-KV']) if not pd.isna(row['NP-KV']) else 0.0
#                     m_p_kv  = float(row['P-KV'])  if not pd.isna(row['P-KV'])  else 0.0
#                     m_np_van= float(row['NP-VAN'])if not pd.isna(row['NP-VAN'])else 0.0
#                     m_p_van = float(row['P-VAN']) if not pd.isna(row['P-VAN']) else 0.0
#                     mask_vec = [m_np_kv, m_p_kv, m_np_van, m_p_van]

#                     graphs.append(g)
#                     labels.append(label_vec)
#                     masks.append(mask_vec)

#                 labels = torch.tensor(labels, dtype=torch.float32)
#                 masks = torch.tensor(masks, dtype=torch.float32)
#                 return graphs, labels, masks

#             train_graphs, train_labels, train_masks = process_df(train_df)
#             val_graphs, val_labels, val_masks = process_df(val_df)

#             self.train_dataset = PagtnDatasetMTL(train_graphs, train_labels, train_masks)
#             self.val_dataset = PagtnDatasetMTL(val_graphs, val_labels, val_masks)

#     def train_dataloader(self):
#         return DataLoader(
#             self.train_dataset,
#             batch_size=self.batch_size,
#             shuffle=True,
#             collate_fn=self._collate_fn,
#             num_workers=self.num_workers,
#         )

#     def val_dataloader(self):
#         return DataLoader(
#             self.val_dataset,
#             batch_size=self.batch_size,
#             shuffle=False,
#             collate_fn=self._collate_fn,
#             num_workers=self.num_workers,
#         )

#     def _collate_fn(self, batch):
#         """
#         Collate a list of (graph, label_vector, mask_vector) into:
#           - batched DGLGraph,
#           - (B, 4) tensor of labels,
#           - (B, 4) tensor of masks.
#         """
#         graphs = [item[0] for item in batch]
#         labels = [item[1] for item in batch]
#         masks = [item[2] for item in batch]

#         batched_graph = dgl.batch(graphs)
#         labels_tensor = torch.stack(labels, dim=0)  # shape (B, 4)
#         masks_tensor = torch.stack(masks, dim=0)    # shape (B, 4)
#         return batched_graph, labels_tensor, masks_tensor