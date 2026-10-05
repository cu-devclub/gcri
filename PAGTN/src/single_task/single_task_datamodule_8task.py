#!/usr/bin/env python
"""Fixed-split, provenance-checked data loading for controlled STL tuning."""

import hashlib
import json
from pathlib import Path

import dgl
import pandas as pd
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, Dataset


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_graph_payload(path: Path):
    # Explicit weights_only=False is required for serialized DGLGraph objects
    # under newer PyTorch releases; the fallback supports older PyTorch.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class PagtnSingleTaskDataset(Dataset):
    def __init__(self, graphs, labels, metadata=None):
        self.graphs = graphs
        self.labels = torch.as_tensor(labels, dtype=torch.float32)
        self.metadata = metadata

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        if self.metadata is None:
            return self.graphs[index], self.labels[index]
        return self.graphs[index], self.labels[index], self.metadata[index]


class PagtnSingleTaskDataModule(pl.LightningDataModule):
    """Load graphs by CSV row ID and apply one immutable cached split."""

    def __init__(
        self,
        csv_path,
        featurized_dir,
        split_cache_path,
        task,
        fold_idx=0,
        batch_size=32,
        num_workers=8,
        pin_memory=False,
        include_metadata=False,
    ):
        super().__init__()
        self.csv_path = Path(csv_path)
        self.featurized_dir = Path(featurized_dir)
        self.split_cache_path = Path(split_cache_path)
        self.task = task
        self.fold_idx = fold_idx
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.include_metadata = include_metadata
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None

    def setup(self, stage=None):
        if self.train_dataset is not None and self.val_dataset is not None:
            return
        for path in (self.csv_path, self.split_cache_path):
            if not path.is_file():
                raise FileNotFoundError(path)
        if not self.featurized_dir.is_dir():
            raise FileNotFoundError(self.featurized_dir)

        frame = pd.read_csv(self.csv_path).reset_index(drop=True)
        required = {"inchi", "compound_name", "smiles", "ri", "group", "stratify_group"}
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{self.task}: CSV missing columns {missing}")
        if frame.empty or frame[list(required)].isna().any().any():
            raise ValueError(f"{self.task}: CSV is empty or has missing required values")

        with self.split_cache_path.open("r", encoding="utf-8") as handle:
            split = json.load(handle)
        actual_hash = sha256_file(self.csv_path)
        if split.get("task") != self.task:
            raise ValueError(f"Split task {split.get('task')} != requested {self.task}")
        if split.get("single_task_csv_sha256") != actual_hash:
            raise ValueError("Single-task CSV SHA-256 does not match the split cache")
        folds = split.get("folds", [])
        if split.get("total_rows") != len(frame) or not folds:
            raise ValueError("Split row count/fold structure does not match the CSV")
        if not 0 <= self.fold_idx < len(folds):
            raise ValueError(f"fold_idx {self.fold_idx} outside 0..{len(folds) - 1}")

        fold = folds[self.fold_idx]
        if int(fold.get("fold", self.fold_idx)) != self.fold_idx:
            raise ValueError("Split fold identity does not match fold_idx")
        has_outer_test = all(
            key in fold
            for key in (
                "inner_train_row_ids",
                "inner_val_row_ids",
                "outer_test_row_ids",
            )
        )
        if has_outer_test:
            train_ids = list(map(int, fold["inner_train_row_ids"]))
            val_ids = list(map(int, fold["inner_val_row_ids"]))
            test_ids = list(map(int, fold["outer_test_row_ids"]))
        else:
            train_ids = list(map(int, fold["train_row_ids"]))
            val_ids = list(map(int, fold["val_row_ids"]))
            test_ids = []

        train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
        expected = set(range(len(frame)))
        if train_set & val_set or train_set & test_set or val_set & test_set:
            raise ValueError("Cached train/validation/test IDs overlap")
        if train_set | val_set | test_set != expected:
            raise ValueError("Cached split does not cover the CSV exactly once")
        if (
            len(train_ids) != len(train_set)
            or len(val_ids) != len(val_set)
            or len(test_ids) != len(test_set)
        ):
            raise ValueError("Cached split contains duplicate row IDs")

        graphs = []
        metadata = []
        for row_id, row in frame.iterrows():
            graph_path = self.featurized_dir / f"{row_id}.pt"
            if not graph_path.is_file():
                raise FileNotFoundError(graph_path)
            payload = load_graph_payload(graph_path)
            if "graph" not in payload:
                raise ValueError(f"{graph_path} has no graph")
            if int(payload.get("row_id", row_id)) != row_id:
                raise ValueError(f"{graph_path} row_id does not match its filename")
            cached_smiles = str(payload.get("smiles", row["smiles"])).strip()
            if cached_smiles != str(row["smiles"]).strip():
                raise ValueError(f"{graph_path} SMILES differs from current CSV row {row_id}")
            graph = payload["graph"]
            if graph.ndata["x"].shape[1] != 94 or graph.edata["edge_attr"].shape[1] != 42:
                raise ValueError(f"{graph_path} has incompatible PAGTN feature dimensions")
            graphs.append(graph)
            metadata.append(
                {
                    "row_id": row_id,
                    "inchi": str(row["inchi"]),
                    "compound_name": str(row["compound_name"]),
                    "smiles": str(row["smiles"]),
                    "group": str(row["group"]),
                }
            )

        # Labels deliberately come from the newly exported CSV. This permits
        # reuse of the six validated legacy graph caches without inheriting
        # their separately serialized floating-point labels.
        labels = frame["ri"].astype("float32").to_numpy()
        train_meta = [metadata[i] for i in train_ids] if self.include_metadata else None
        val_meta = [metadata[i] for i in val_ids] if self.include_metadata else None
        test_meta = [metadata[i] for i in test_ids] if self.include_metadata else None
        self.train_dataset = PagtnSingleTaskDataset(
            [graphs[i] for i in train_ids], labels[train_ids], train_meta
        )
        self.val_dataset = PagtnSingleTaskDataset(
            [graphs[i] for i in val_ids], labels[val_ids], val_meta
        )
        self.test_dataset = (
            PagtnSingleTaskDataset(
                [graphs[i] for i in test_ids], labels[test_ids], test_meta
            )
            if has_outer_test
            else None
        )
        print(
            f"{self.task} fold {self.fold_idx}: loaded {len(frame)} graphs; "
            f"train={len(train_ids)}, validation={len(val_ids)}, "
            f"outer_test={len(test_ids)}; CSV SHA-256={actual_hash}"
        )

    @staticmethod
    def _collate(batch):
        graphs = dgl.batch([item[0] for item in batch])
        labels = torch.stack([item[1] for item in batch])
        if len(batch[0]) == 2:
            return graphs, labels
        keys = batch[0][2].keys()
        metadata = {key: [item[2][key] for item in batch] for key in keys}
        return graphs, labels, metadata

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self._collate,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            # Repeated Optuna Trainers exposed worker/file-descriptor leakage
            # on CUAIM. Do not retain worker processes between epochs/trials.
            persistent_workers=False,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self._collate,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=False,
        )

    def test_dataloader(self):
        if self.test_dataset is None:
            raise RuntimeError(
                "No outer-test dataset is configured for this split cache."
            )
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self._collate,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=False,
        )
