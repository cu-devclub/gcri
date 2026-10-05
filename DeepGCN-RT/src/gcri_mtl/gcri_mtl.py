"""Shared data, model, loss, and evaluation code for DeepGCN-RT multitask GCRI."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from dataset import feature_to_dgl_graph, smiles2graph
from models import GCNModelWithEdgeAFPreadout


# Preserve the established tensor/checkpoint order. Reorder only exported tables.
TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)
DISPLAY_TASK_ORDER = (
    "NP-KV", "SP-KV", "MP-KV", "P-KV",
    "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN",
)
TASK_LABEL_COUNTS = (406, 11049, 3569, 32068, 6294, 3434, 78, 54)
TASK_WEIGHT_OPTIONS = {
    "equal": (1.0,) * 8,
    "balanced": (8.9, 1.7, 3.0, 1.0, 2.3, 3.1, 20.3, 24.4),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def paths(pagtn_root: Path, cache_root: Path) -> dict[str, Path]:
    return {
        "csv": pagtn_root / "data" / "multi_task_8RI_NIST_midpolar_full.csv",
        "tuning_split": pagtn_root / "data" / "splits" / "optuna_8task_full_80_20_seed72.json",
        "kfold_split": pagtn_root / "data" / "splits" / "mtl8_full_k5_seed72.json",
        "graphs": cache_root / "graphs.bin",
        "manifest": cache_root / "manifest.json",
    }


def prepare_graphs(pagtn_root: Path, cache_root: Path, force: bool = False) -> dict:
    item = paths(pagtn_root.resolve(), cache_root.resolve())
    csv_hash = sha256(item["csv"])
    if item["graphs"].is_file() and item["manifest"].is_file() and not force:
        manifest = json.loads(item["manifest"].read_text())
        if manifest.get("csv_sha256") == csv_hash:
            print(f"Multitask graph cache is current ({manifest['rows']} graphs)")
            return manifest

    frame = pd.read_csv(item["csv"])
    required = {"smiles", *(f"{task}_value" for task in TASK_ORDER), *TASK_ORDER}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Combined CSV lacks required columns: {sorted(missing)}")
    if frame["smiles"].isna().any():
        raise ValueError("Missing SMILES values are not allowed")

    labels = np.zeros((len(frame), len(TASK_ORDER)), dtype=np.float32)
    masks = np.zeros_like(labels)
    for task_index, task in enumerate(TASK_ORDER):
        mask = pd.to_numeric(frame[task], errors="raise").to_numpy(dtype=np.float32)
        value = pd.to_numeric(frame[f"{task}_value"], errors="coerce").to_numpy(dtype=np.float32)
        if not np.isin(mask, [0.0, 1.0]).all():
            raise ValueError(f"{task}: mask must contain only zero and one")
        if np.isnan(value[mask == 1]).any():
            raise ValueError(f"{task}: a labeled row has a missing target")
        labels[:, task_index] = np.nan_to_num(value, nan=0.0)
        masks[:, task_index] = mask

    observed_counts = tuple(int(x) for x in masks.sum(axis=0))
    if observed_counts != TASK_LABEL_COUNTS:
        raise ValueError(
            f"Label counts changed: observed {observed_counts}, expected {TASK_LABEL_COUNTS}"
        )

    graphs = []
    for row_id, smiles in enumerate(frame["smiles"].astype(str)):
        try:
            graphs.append(feature_to_dgl_graph(smiles2graph(smiles)))
        except Exception as exc:
            raise ValueError(f"Graph conversion failed at row {row_id}: {smiles}") from exc
        if row_id % 1000 == 0:
            print(f"Featurized {row_id + 1}/{len(frame)}", flush=True)

    item["graphs"].parent.mkdir(parents=True, exist_ok=True)
    dgl.save_graphs(
        str(item["graphs"]), graphs,
        {"labels": torch.from_numpy(labels), "masks": torch.from_numpy(masks)},
    )
    manifest = {
        "model": "DeepGCN-RT-MTL",
        "rows": len(frame),
        "labels": int(masks.sum()),
        "task_order": list(TASK_ORDER),
        "task_label_counts": dict(zip(TASK_ORDER, observed_counts)),
        "csv": str(item["csv"]),
        "csv_sha256": csv_hash,
        "tuning_split": str(item["tuning_split"]),
        "tuning_split_sha256": sha256(item["tuning_split"]),
        "kfold_split": str(item["kfold_split"]),
        "kfold_split_sha256": sha256(item["kfold_split"]),
        "node_dim": int(graphs[0].ndata["node_feat"].shape[1]),
        "edge_dim": int(graphs[0].edata["edge_feat"].shape[1]),
        "feature_source": "unchanged DeepGCN-RT feature pipeline",
    }
    item["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(graphs)} graphs to {item['graphs']}")
    return manifest


class IndexedMTLDataset(Dataset):
    def __init__(self, graphs, labels: torch.Tensor, masks: torch.Tensor, row_ids):
        self.graphs, self.labels, self.masks = graphs, labels, masks
        self.row_ids = list(map(int, row_ids))

    def __len__(self):
        return len(self.row_ids)

    def __getitem__(self, index):
        row_id = self.row_ids[index]
        return self.graphs[row_id], self.labels[row_id], self.masks[row_id], row_id


def collate_mtl(samples):
    graphs, labels, masks, row_ids = zip(*samples)
    return (
        dgl.batch(graphs), torch.stack(labels), torch.stack(masks),
        torch.tensor(row_ids, dtype=torch.long),
    )


class DeepGCNRTMTL(GCNModelWithEdgeAFPreadout):
    """Original DeepGCN-RT encoder/readout with only its scalar head widened."""

    def __init__(self, *, node_in_dim, edge_in_dim, hidden_dim, num_layers,
                 dropout, n_tasks=len(TASK_ORDER), gru_steps=2):
        super().__init__(
            node_in_dim=node_in_dim,
            edge_in_dim=edge_in_dim,
            hidden_feats=[hidden_dim] * num_layers,
            activation=F.relu,
            residual=True,
            output_norm="none",
            dropout=dropout,
            gru_out_layer=gru_steps,
            update_func="no_relu",
        )
        if self.out[-1].out_features != 1:
            raise RuntimeError("Unexpected upstream DeepGCN-RT output head")
        self.out[-1] = nn.Linear(self.out[-1].in_features, n_tasks)
        self.n_tasks = n_tasks


def masked_weighted_smooth_l1(pred, target, mask, weights):
    if pred.shape != target.shape or target.shape != mask.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape}, target={target.shape}, mask={mask.shape}")
    element_loss = F.smooth_l1_loss(pred, target, reduction="none")
    weighted_mask = mask * weights.reshape(1, -1)
    return (element_loss * weighted_mask).sum() / weighted_mask.sum().clamp_min(1e-8)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False
    torch.use_deterministic_algorithms(True)
    dgl.seed(seed)
    dgl.random.seed(seed)


def validate_partition(split: dict, rows: int, *, fold_index: int) -> tuple[list[int], list[int]]:
    if tuple(split.get("task_order", ())) != TASK_ORDER:
        raise RuntimeError("Split task order does not match the established tensor order")
    fold = split["folds"][fold_index]
    train_ids = list(map(int, fold["train_row_ids"]))
    valid_ids = list(map(int, fold["val_row_ids"]))
    if set(train_ids) & set(valid_ids):
        raise RuntimeError("Training and validation row IDs overlap")
    if sorted(train_ids + valid_ids) != list(range(rows)):
        raise RuntimeError("Partition does not cover every combined-dataset row exactly once")
    return train_ids, valid_ids


def load_cached_data(pagtn_root: Path, cache_root: Path, split_kind: str, fold_index: int):
    item = paths(pagtn_root.resolve(), cache_root.resolve())
    manifest = json.loads(item["manifest"].read_text())
    if manifest["csv_sha256"] != sha256(item["csv"]):
        raise RuntimeError("Graph cache is stale relative to the combined CSV")
    split_path = item[f"{split_kind}_split"]
    if manifest[f"{split_kind}_split_sha256"] != sha256(split_path):
        raise RuntimeError(f"Graph cache is stale relative to {split_kind} split")
    split = json.loads(split_path.read_text())
    if split.get("dataset_sha256") != manifest["csv_sha256"]:
        raise RuntimeError("Split JSON refers to a different combined CSV")
    train_ids, valid_ids = validate_partition(split, manifest["rows"], fold_index=fold_index)
    graphs, tensors = dgl.load_graphs(str(item["graphs"]))
    labels, masks = tensors["labels"].float(), tensors["masks"].float()
    expected = (manifest["rows"], len(TASK_ORDER))
    if tuple(labels.shape) != expected or tuple(masks.shape) != expected:
        raise RuntimeError(f"Cached label/mask shapes must both be {expected}")
    return {
        "graphs": graphs, "labels": labels, "masks": masks,
        "train_ids": train_ids, "valid_ids": valid_ids,
        "manifest": manifest, "split_path": split_path,
        "split_sha256": sha256(split_path), "csv_path": item["csv"],
    }


def evaluate(model, loader, device, task_weights):
    model.eval()
    abs_sum = torch.zeros(len(TASK_ORDER), device=device)
    count = torch.zeros(len(TASK_ORDER), device=device)
    loss_num = torch.tensor(0.0, device=device)
    loss_den = torch.tensor(0.0, device=device)
    records = []
    with torch.no_grad():
        for graph, target, mask, row_ids in loader:
            graph, target, mask = graph.to(device), target.to(device), mask.to(device)
            pred = model(graph)
            weighted_mask = mask * task_weights.reshape(1, -1)
            per_element = F.smooth_l1_loss(pred, target, reduction="none")
            loss_num += (per_element * weighted_mask).sum()
            loss_den += weighted_mask.sum()
            abs_sum += (torch.abs(pred - target) * mask).sum(dim=0)
            count += mask.sum(dim=0)
            records.append((row_ids.numpy(), target.cpu().numpy(), pred.cpu().numpy(), mask.cpu().numpy()))
    if not torch.all(count > 0):
        raise RuntimeError(f"Evaluation partition lacks labels for tasks: {count.tolist()}")
    task_mae = abs_sum / count
    return {
        "loss": float((loss_num / loss_den.clamp_min(1e-8)).item()),
        "task_mae": task_mae.cpu().numpy(),
        "macro_mae": float(task_mae.mean().item()),
        "records": records,
    }
