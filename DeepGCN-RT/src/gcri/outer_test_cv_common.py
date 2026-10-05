"""Strict outer-test CV data/provenance helpers for DeepGCN GCRI models."""

from __future__ import annotations

import json
from pathlib import Path

import dgl
import torch
from torch.utils.data import Dataset

from gcri_data import IndexedGraphDataset, collate_indexed, sha256


SPLIT_SCHEMA = "gcri_pagtn_outer_test_cv_v1"
TRAINING_PROTOCOL = "gcri_deepgcn_outer_test_cv_noprune_v2"
TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)
DISPLAY_TASK_ORDER = (
    "NP-KV", "SP-KV", "MP-KV", "P-KV",
    "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN",
)


class IndexedMTLDataset(Dataset):
    """Index the immutable combined graph/tensor cache by split row IDs."""

    def __init__(self, graphs, labels: torch.Tensor, masks: torch.Tensor, row_ids):
        self.graphs, self.labels, self.masks = graphs, labels, masks
        self.row_ids = list(map(int, row_ids))

    def __len__(self):
        return len(self.row_ids)

    def __getitem__(self, index):
        row_id = self.row_ids[index]
        return self.graphs[row_id], self.labels[row_id], self.masks[row_id], row_id


def _partition(fold: dict, total_rows: int) -> tuple[list[int], list[int], list[int]]:
    train_ids = list(map(int, fold["inner_train_row_ids"]))
    valid_ids = list(map(int, fold["inner_val_row_ids"]))
    test_ids = list(map(int, fold["outer_test_row_ids"]))
    train, valid, test = set(train_ids), set(valid_ids), set(test_ids)
    if train & valid or train & test or valid & test:
        raise RuntimeError("Inner-train, inner-validation, and outer-test IDs overlap")
    if train | valid | test != set(range(total_rows)):
        raise RuntimeError("The strict three-way partition does not cover every row")
    if not train or not valid or not test:
        raise RuntimeError("A strict CV partition is empty")
    return train_ids, valid_ids, test_ids


def _read_split(split_path: Path, fold_index: int) -> tuple[dict, dict]:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split.get("schema") != SPLIT_SCHEMA:
        raise RuntimeError(f"Expected split schema {SPLIT_SCHEMA!r}")
    if split.get("n_splits") != 5 or len(split.get("folds", [])) != 5:
        raise RuntimeError("Expected five complete outer folds")
    fold = split["folds"][fold_index]
    if int(fold.get("fold", fold_index)) != fold_index:
        raise RuntimeError("Outer-fold identity mismatch")
    return split, fold


def load_mtl_outer_test_data(
    pagtn_root: Path, cache_root: Path, split_path: Path, fold_index: int
) -> dict:
    pagtn_root, cache_root, split_path = (
        pagtn_root.resolve(), cache_root.resolve(), split_path.resolve()
    )
    csv_path = pagtn_root / "data" / "multi_task_8RI_NIST_midpolar_full.csv"
    manifest_path = cache_root / "manifest.json"
    graph_path = cache_root / "graphs.bin"
    for path in (csv_path, manifest_path, graph_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    csv_hash = sha256(csv_path)
    if manifest.get("csv_sha256") != csv_hash:
        raise RuntimeError("MTL graph cache is stale relative to the combined CSV")
    split, fold = _read_split(split_path, fold_index)
    if split.get("dataset_sha256") != csv_hash:
        raise RuntimeError("Strict MTL split refers to a different combined CSV")
    if split.get("task_order") != list(TASK_ORDER):
        raise RuntimeError("Strict MTL split task order differs from tensor order")
    total_rows = int(manifest["rows"])
    if int(split.get("total_rows", -1)) != total_rows:
        raise RuntimeError("Strict MTL split and graph cache row counts differ")
    train_ids, valid_ids, test_ids = _partition(fold, total_rows)
    graphs, tensors = dgl.load_graphs(str(graph_path))
    labels, masks = tensors["labels"].float(), tensors["masks"].float()
    expected = (total_rows, len(TASK_ORDER))
    if len(graphs) != total_rows or tuple(labels.shape) != expected or tuple(masks.shape) != expected:
        raise RuntimeError("MTL graph/tensor cache dimensions are inconsistent")
    return {
        "graphs": graphs,
        "labels": labels,
        "masks": masks,
        "inner_train_ids": train_ids,
        "inner_valid_ids": valid_ids,
        "outer_test_ids": test_ids,
        "manifest": manifest,
        "split": split,
        "fold": fold,
        "csv_path": csv_path,
        "split_path": split_path,
        "split_sha256": sha256(split_path),
    }


def load_stl_outer_test_data(
    pagtn_root: Path, cache_root: Path, split_path: Path, task: str, fold_index: int
) -> dict:
    pagtn_root, cache_root, split_path = (
        pagtn_root.resolve(), cache_root.resolve(), split_path.resolve()
    )
    csv_path = pagtn_root / "data" / "single-tasks-8task-full" / f"{task}_single_task.csv"
    task_cache = cache_root / task
    manifest_path = task_cache / "manifest.json"
    graph_path = task_cache / "graphs.bin"
    for path in (csv_path, manifest_path, graph_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    csv_hash = sha256(csv_path)
    if manifest.get("csv_sha256") != csv_hash:
        raise RuntimeError(f"{task}: graph cache is stale relative to endpoint CSV")
    split, fold = _read_split(split_path, fold_index)
    if split.get("task") != task:
        raise RuntimeError(f"{task}: strict split task identity mismatch")
    if split.get("single_task_csv_sha256") != csv_hash:
        raise RuntimeError(f"{task}: strict split refers to a different endpoint CSV")
    total_rows = int(manifest["rows"])
    if int(split.get("total_rows", -1)) != total_rows:
        raise RuntimeError(f"{task}: strict split and graph cache row counts differ")
    train_ids, valid_ids, test_ids = _partition(fold, total_rows)
    graphs, tensors = dgl.load_graphs(str(graph_path))
    labels = tensors["labels"].float()
    if len(graphs) != total_rows or len(labels) != total_rows:
        raise RuntimeError(f"{task}: graph/label cache dimensions are inconsistent")
    return {
        "graphs": graphs,
        "labels": labels,
        "inner_train_ids": train_ids,
        "inner_valid_ids": valid_ids,
        "outer_test_ids": test_ids,
        "manifest": manifest,
        "split": split,
        "fold": fold,
        "csv_path": csv_path,
        "split_path": split_path,
        "split_sha256": sha256(split_path),
    }


def validate_mtl_tuning_manifest(path: Path) -> tuple[dict, dict]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    counts = manifest.get("trial_counts", {})
    if (
        manifest.get("status") != "FINALIZED"
        or manifest.get("model") != "DeepGCN-RT-MTL"
        or manifest.get("protocol") != "pagtn-matched-noprune"
        or manifest.get("pruner") != "NopPruner"
        or manifest.get("target_complete_trials") != 30
        or counts.get("COMPLETE") != 30
        or counts.get("RUNNING") != 0
        or counts.get("WAITING") != 0
    ):
        raise RuntimeError("DeepGCN-MTL tuning manifest is not finalized at 30 COMPLETE no-pruning trials")
    return manifest, manifest["best_params"]


def validate_stl_tuning_manifest(path: Path, task: str) -> tuple[dict, dict, dict]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("status") != "FINALIZED"
        or manifest.get("model") != "DeepGCN-STL matched"
        or manifest.get("protocol") != "pagtn-matched-noprune"
        or manifest.get("pruner") != "NopPruner"
        or manifest.get("target_complete_trials_per_endpoint") != 30
    ):
        raise RuntimeError("DeepGCN-STL matched tuning manifest is not finalized under V2 no-pruning")
    selected = manifest.get("tasks", {}).get(task)
    if selected is None:
        raise RuntimeError(f"{task}: no finalized tuning selection")
    counts = selected.get("trial_counts", {})
    if counts.get("COMPLETE") != 30 or counts.get("RUNNING") != 0 or counts.get("WAITING") != 0:
        raise RuntimeError(f"{task}: tuning study is not frozen at 30 COMPLETE inactive trials")
    return manifest, selected, selected["best_params"]


__all__ = [
    "DISPLAY_TASK_ORDER", "IndexedGraphDataset", "IndexedMTLDataset",
    "SPLIT_SCHEMA", "TASK_ORDER", "TRAINING_PROTOCOL", "collate_indexed",
    "load_mtl_outer_test_data", "load_stl_outer_test_data", "sha256",
    "validate_mtl_tuning_manifest", "validate_stl_tuning_manifest",
]
