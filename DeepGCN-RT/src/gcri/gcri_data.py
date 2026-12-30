"""GCRI data loading and graph caching for the published DeepGCN-RT model."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import dgl
import pandas as pd
import torch
from torch.utils.data import Dataset

from dataset import feature_to_dgl_graph, smiles2graph


TASKS = ("SP-KV", "NP-KV", "P-KV", "SP-VAN", "NP-VAN", "P-VAN", "MP-KV", "MP-VAN")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def task_paths(pagtn_root: Path, cache_root: Path, task: str) -> dict[str, Path]:
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}; expected one of {TASKS}")
    return {
        "csv": pagtn_root / "data" / "single-tasks-8task-full" / f"{task}_single_task.csv",
        "split": pagtn_root / "data" / "splits" / "single_tasks_8task_kfold" / f"{task}_k5_seed72.json",
        "graphs": cache_root / task / "graphs.bin",
        "manifest": cache_root / task / "manifest.json",
    }


def prepare_task(pagtn_root: Path, cache_root: Path, task: str, force: bool = False) -> dict:
    paths = task_paths(pagtn_root, cache_root, task)
    if paths["graphs"].exists() and paths["manifest"].exists() and not force:
        manifest = json.loads(paths["manifest"].read_text())
        if manifest.get("csv_sha256") == sha256(paths["csv"]):
            print(f"{task}: cache is current ({manifest['rows']} graphs)")
            return manifest

    frame = pd.read_csv(paths["csv"])
    required = {"smiles", "ri"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{paths['csv']} lacks columns: {sorted(missing)}")
    if frame["smiles"].isna().any() or frame["ri"].isna().any():
        raise ValueError(f"{task}: missing SMILES or RI values are not allowed")

    graphs = []
    for row_id, smiles in enumerate(frame["smiles"].astype(str)):
        try:
            graphs.append(feature_to_dgl_graph(smiles2graph(smiles)))
        except Exception as exc:
            raise ValueError(f"{task}: graph conversion failed at row {row_id}: {smiles}") from exc
        if row_id % 1000 == 0:
            print(f"{task}: featurized {row_id + 1}/{len(frame)}")

    paths["graphs"].parent.mkdir(parents=True, exist_ok=True)
    labels = torch.tensor(frame["ri"].to_numpy(), dtype=torch.float32)
    dgl.save_graphs(str(paths["graphs"]), graphs, {"labels": labels})
    manifest = {
        "task": task,
        "rows": len(frame),
        "csv": str(paths["csv"]),
        "csv_sha256": sha256(paths["csv"]),
        "split": str(paths["split"]),
        "split_sha256": sha256(paths["split"]),
        "node_dim": int(graphs[0].ndata["node_feat"].shape[1]),
        "edge_dim": int(graphs[0].edata["edge_feat"].shape[1]),
        "feature_source": "DeepGCN-RT feature_ops.py at upstream commit 1baadfafc0b76db42a66842d87e6704ae226b751",
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{task}: wrote {len(graphs)} graphs to {paths['graphs']}")
    return manifest


class IndexedGraphDataset(Dataset):
    def __init__(self, graphs, labels: torch.Tensor, row_ids: list[int]):
        self.graphs = graphs
        self.labels = labels
        self.row_ids = row_ids

    def __len__(self) -> int:
        return len(self.row_ids)

    def __getitem__(self, index: int):
        row_id = self.row_ids[index]
        return self.graphs[row_id], self.labels[row_id], row_id


def collate_indexed(samples):
    graphs, labels, row_ids = zip(*samples)
    return dgl.batch(graphs), torch.stack(labels), torch.tensor(row_ids, dtype=torch.long)

