# datamodule.py with identity metadata included in batches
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


KNOWN_TASK_ORDER = (
    "SP-KV",
    "NP-KV",
    "P-KV",
    "SP-VAN",
    "NP-VAN",
    "P-VAN",
    "MP-KV",
    "MP-VAN",
)


class PagtnDatasetMTL(Dataset):
    """
    Dataset returning graph, labels, masks, and metadata.
    Metadata is used only for prediction/export, and ignored during training.
    """
    def __init__(self, graphs, labels, masks, metas=None):
        self.graphs = graphs
        self.labels = labels
        self.masks = masks
        self.metas = metas if metas is not None else [{} for _ in range(len(graphs))]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx], self.labels[idx], self.masks[idx], self.metas[idx]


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
        split_cache_path=None,
        fold_idx=None,
        include_metadata=True,
        task_order=None,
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
        self.split_cache_path = split_cache_path
        self.fold_idx = fold_idx
        self.include_metadata = include_metadata
        self.task_order = tuple(task_order) if task_order is not None else None
        if self.task_order is not None:
            if not self.task_order or len(set(self.task_order)) != len(self.task_order):
                raise ValueError(f"task_order must be nonempty and unique, got {self.task_order}")
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        self._records_df = None

    def _load_pt_safe(self, file_path):
        return torch.load(file_path, map_location="cpu")

    def _validate_label_mask(self, labels, masks, source):
        if labels.ndim != 1 or masks.ndim != 1 or labels.shape != masks.shape:
            raise ValueError(
                f"{source}: labels and masks must be same-width 1D tensors; "
                f"got labels={tuple(labels.shape)}, masks={tuple(masks.shape)}"
            )
        if self.task_order is not None and labels.numel() != len(self.task_order):
            raise ValueError(
                f"{source}: expected {len(self.task_order)} task values for "
                f"{self.task_order}, got {labels.numel()}"
            )

    def setup(self, stage=None):
        # The fixed Optuna split is identical across trials. Once this process has
        # loaded the graph cache, reuse it instead of reading 45,718 files again.
        if self.train_dataset is not None and self.val_dataset is not None:
            return

        if self.use_featurized:
            if not self.featurized_dir or not os.path.exists(self.featurized_dir):
                raise ValueError("When use_featurized is True, provide a valid featurized_dir.")

            records = []
            for root, dirs, files in os.walk(self.featurized_dir):
                dirs.sort()

                for file in sorted(files):
                    if not file.endswith(".pt"):
                        continue
                    file_path = os.path.join(root, file)
                    try:
                        data = self._load_pt_safe(file_path)
                    except Exception as e:
                        print(f"Error loading {file_path}: {e}")
                        continue

                    required = ["graph", "labels", "masks", "smiles", "stratify_group"]
                    if not all(k in data for k in required):
                        print(f"{file_path} missing keys {required}. Skipping.")
                        continue
                    
                    row_id = data.get("row_id")

                    if row_id is None:
                        stem = os.path.splitext(file)[0]

                        if stem.isdigit():
                            row_id = int(stem)
                        else:
                            raise ValueError(
                                f"Cannot determine row_id for {file_path}"
                            )
                    records.append({
                        "file_path": file_path,
                        "pt_name": os.path.basename(file_path),

                        "row_id": int(row_id),

                        "smiles": str(data.get("smiles", "")),
                        "canonical_smiles": str(
                            data.get(
                                "canonical_smiles",
                                data.get("smiles", "")
                            )
                        ),
                        "InChI": data.get(
                            "InChI",
                            data.get("inchi", None)
                        ),
                        "compound_name": data.get(
                            "compound_name",
                            data.get("name", None)
                        ),
                        "stratify_group": data["stratify_group"],
                    })
                    

            if not records:
                raise ValueError(f"No valid .pt files found in {self.featurized_dir}.")

            self._records_df = pd.DataFrame(records).reset_index(drop=False).rename(columns={"index": "dataset_index"})

            test_df = None
            if self.split_cache_path and self.fold_idx is not None:
                import json
                with open(self.split_cache_path, "r", encoding="utf-8") as f:
                    split_payload = json.load(f)
                folds = split_payload["folds"]
                if not (0 <= self.fold_idx < len(folds)):
                    raise ValueError(f"fold_idx {self.fold_idx} out of range (0..{len(folds)-1})")
                
                fold = folds[self.fold_idx]

                if all(
                    key in fold
                    for key in (
                        "inner_train_row_ids",
                        "inner_val_row_ids",
                        "outer_test_row_ids",
                    )
                ):
                    train_ids = set(int(x) for x in fold["inner_train_row_ids"])
                    val_ids = set(int(x) for x in fold["inner_val_row_ids"])
                    test_ids = set(int(x) for x in fold["outer_test_row_ids"])
                    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
                        raise ValueError(
                            f"Fold {self.fold_idx} has overlapping inner-train, "
                            "inner-validation, or outer-test row IDs."
                        )
                    requested_ids = train_ids | val_ids | test_ids
                    available_ids = set(self._records_df["row_id"].astype(int))
                    missing_ids = requested_ids - available_ids
                    if missing_ids:
                        raise ValueError(
                            "Split references row IDs absent from the graph cache: "
                            f"{sorted(missing_ids)[:20]}"
                        )
                    if requested_ids != available_ids:
                        raise ValueError(
                            f"Fold {self.fold_idx} does not partition every cached row "
                            "exactly once."
                        )
                    train_df = self._records_df[
                        self._records_df["row_id"].isin(train_ids)
                    ].copy().reset_index(drop=True)
                    val_df = self._records_df[
                        self._records_df["row_id"].isin(val_ids)
                    ].copy().reset_index(drop=True)
                    test_df = self._records_df[
                        self._records_df["row_id"].isin(test_ids)
                    ].copy().reset_index(drop=True)

                elif (
                    "train_row_ids" in fold
                    and "val_row_ids" in fold
                ):

                    train_ids = set(
                        int(x) for x in fold["train_row_ids"]
                    )

                    val_ids = set(
                        int(x) for x in fold["val_row_ids"]
                    )

                    train_df = self._records_df[
                        self._records_df["row_id"].isin(train_ids)
                    ].copy()

                    val_df = self._records_df[
                        self._records_df["row_id"].isin(val_ids)
                    ].copy()

                    # Verify that every requested ID was found
                    found_train_ids = set(
                        train_df["row_id"].astype(int)
                    )

                    found_val_ids = set(
                        val_df["row_id"].astype(int)
                    )

                    missing_train = train_ids - found_train_ids
                    missing_val = val_ids - found_val_ids

                    if missing_train:
                        raise ValueError(
                            f"Missing training row_ids: "
                            f"{sorted(missing_train)[:20]}"
                        )

                    if missing_val:
                        raise ValueError(
                            f"Missing validation row_ids: "
                            f"{sorted(missing_val)[:20]}"
                        )

                    train_df = train_df.reset_index(drop=True)
                    val_df = val_df.reset_index(drop=True)

                else:

                    # Compatibility with old split JSON
                    print(
                        "[WARN] Split JSON has no row_ids. "
                        "Falling back to positional indices."
                    )

                    tr_idx = fold["train_idx"]
                    va_idx = fold["val_idx"]

                    train_df = (
                        self._records_df
                        .iloc[tr_idx]
                        .reset_index(drop=True)
                    )

                    val_df = (
                        self._records_df
                        .iloc[va_idx]
                        .reset_index(drop=True)
                    )

                
            else:
                df = self._records_df
                train_df, val_df = train_test_split(
                    df,
                    test_size=self.split_ratio,
                    random_state=self.random_state,
                    stratify=df["stratify_group"] if self.stratify else None
                )

            def build_dataset_from_pt(df):
                graphs, labels, masks, metas = [], [], [], []
                for _, row in df.iterrows():
                    d = self._load_pt_safe(row["file_path"])
                    lbl = d["labels"]
                    msk = d["masks"]
                    if not torch.is_tensor(lbl):
                        lbl = torch.tensor(lbl, dtype=torch.float32)
                    if not torch.is_tensor(msk):
                        msk = torch.tensor(msk, dtype=torch.float32)
                    self._validate_label_mask(lbl, msk, row["file_path"])

                    graphs.append(d["graph"])
                    labels.append(lbl.float())
                    masks.append(msk.float())
                    
                    if self.include_metadata:
                        metas.append({
                            "row_id": int(row["row_id"]),
                            "dataset_index": int(row["dataset_index"]),
                            "file_path": str(row["file_path"]),
                            "pt_name": str(row["pt_name"]),
                            "smiles": str(row["smiles"]),
                            "canonical_smiles": str(row["canonical_smiles"]),
                            "InChI": None if pd.isna(row.get("InChI", None)) else row.get("InChI", None),
                            "compound_name": None if pd.isna(row.get("compound_name", None)) else row.get("compound_name", None),
                        })
                    else:
                        metas.append({})

                return PagtnDatasetMTL(
                    graphs,
                    torch.stack(labels, dim=0),
                    torch.stack(masks, dim=0),
                    metas
                )

            self.train_dataset = build_dataset_from_pt(train_df)
            self.val_dataset = build_dataset_from_pt(val_df)
            self.test_dataset = (
                build_dataset_from_pt(test_df) if test_df is not None else None
            )

        else:
            if not self.csv_path or not os.path.exists(self.csv_path):
                raise ValueError("When use_featurized=False, you must provide a valid csv_path.")

            data_df = pd.read_csv(self.csv_path)
            if self.task_order is None:
                self.task_order = tuple(
                    task
                    for task in KNOWN_TASK_ORDER
                    if task in data_df.columns and f"{task}_value" in data_df.columns
                )
                if not self.task_order:
                    raise ValueError("Could not infer any task columns from the CSV.")
            required_cols = {"smiles", "stratify_group"}
            required_cols.update(self.task_order)
            required_cols.update(f"{task}_value" for task in self.task_order)
            if not required_cols.issubset(data_df.columns):
                raise ValueError(f"CSV must contain columns {required_cols}.")

            data_df = data_df.reset_index(drop=False).rename(columns={"index": "dataset_index"})
            train_df, val_df = train_test_split(
                data_df,
                test_size=self.split_ratio,
                random_state=self.random_state,
                stratify=data_df["stratify_group"] if self.stratify else None
            )

            atom_featurizer = PAGTNAtomFeaturizer(atom_data_field="x")
            edge_featurizer = PAGTNEdgeFeaturizer(
                bond_data_field="edge_attr",
                **self.featurizer_kwargs
            )

            def process_df(df):
                graphs, labels, masks, metas = [], [], [], []
                for _, row in df.iterrows():
                    s = str(row["smiles"]).strip()
                    g = smiles_to_complete_graph(
                        s,
                        add_self_loop=True,
                        node_featurizer=atom_featurizer,
                        edge_featurizer=edge_featurizer
                    )

                    label_vec = [
                        row[f"{task}_value"] if not pd.isna(row[f"{task}_value"]) else 0.0
                        for task in self.task_order
                    ]
                    mask_vec = [
                        float(row[task]) if not pd.isna(row[task]) else 0.0
                        for task in self.task_order
                    ]
                    graphs.append(g)
                    label_tensor = torch.tensor(label_vec, dtype=torch.float32)
                    mask_tensor = torch.tensor(mask_vec, dtype=torch.float32)
                    self._validate_label_mask(label_tensor, mask_tensor, s)
                    labels.append(label_tensor)
                    masks.append(mask_tensor)
                    metas.append({
                        "dataset_index": int(row["dataset_index"]),
                        "file_path": None,
                        "pt_name": None,
                        "smiles": s,
                        "canonical_smiles": str(row.get("canonical_smiles", s)),
                        "InChI": row.get("InChI", row.get("inchi", None)),
                        "compound_name": row.get("compound_name", row.get("name", None)),
                    })

                return PagtnDatasetMTL(graphs, torch.stack(labels, dim=0), torch.stack(masks, dim=0), metas)

            self.train_dataset = process_df(train_df)
            self.val_dataset = process_df(val_df)

    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=self._collate_fn,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=self._collate_fn,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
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
            collate_fn=self._collate_fn,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def _collate_fn(self, batch):
        graphs = [item[0] for item in batch]
        labels = [item[1] for item in batch]
        masks = [item[2] for item in batch]
        metas = [item[3] for item in batch]

        batched_graph = dgl.batch(graphs)
        labels_tensor = torch.stack(labels, dim=0)
        masks_tensor = torch.stack(masks, dim=0)

        meta_batch = {}
        if metas:
            keys = sorted(set().union(*[m.keys() for m in metas]))
            for k in keys:
                meta_batch[k] = [m.get(k, None) for m in metas]

        return batched_graph, labels_tensor, masks_tensor, meta_batch
