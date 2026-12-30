"""Immutable definitions for the fixed-capacity structural comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA = "gcri_fixed_candidate4_structural_v2_seed72"
PROTOCOL_TAG = "FIXED_C4_STRUCTURAL_V2_SEED72"
DATASET_SHA256 = "b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b"
PRIMARY_SPLIT_SHA256 = "03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0"
MORGAN_SPLIT_SHA256 = "2a960a9bb3680c5fbe2f776c80d9ad8346edd3772cd3775983aeb9a2305b8381"
CANDIDATE_SOURCE_SHA256 = "b4fe2f29ec988a086bec42b5f6da7a9e226e4a4dd44355cddd346e3aad09cad6"
FINAL_SEEDS = (72,)
SPLIT_SCHEMES = ("primary", "morgan_cluster")
INTERNAL_TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)
DISPLAY_TASK_ORDER = (
    "NP-KV", "SNP-KV", "MP-KV", "P-KV",
    "NP-VAN", "SNP-VAN", "MP-VAN", "P-VAN",
)
DISPLAY_NAME = {
    "SP-KV": "SNP-KV", "NP-KV": "NP-KV", "MP-KV": "MP-KV", "P-KV": "P-KV",
    "SP-VAN": "SNP-VAN", "NP-VAN": "NP-VAN", "MP-VAN": "MP-VAN", "P-VAN": "P-VAN",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_fixed_config(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA or payload.get("protocol_tag") != PROTOCOL_TAG:
        raise ValueError("Fixed-comparison configuration schema/tag mismatch")
    if payload.get("candidate_id") != 4:
        raise ValueError("The fixed comparison must use prespecified candidate 4")
    if payload.get("candidate_source_sha256") != CANDIDATE_SOURCE_SHA256:
        raise ValueError("Candidate-source hash differs from the frozen protocol")
    if tuple(payload.get("seeds", ())) != FINAL_SEEDS:
        raise ValueError("Final seeds differ from the frozen protocol")
    if tuple(payload.get("split_schemes", ())) != SPLIT_SCHEMES:
        raise ValueError("Split schemes differ from the frozen protocol")
    training = payload.get("training", {})
    expected_training = {
        "batch_size": 32, "weight_decay": 0.0, "max_epochs": 200,
        "min_epochs": 50, "patience": 30, "min_delta": 0.001,
        "mtl_task_weight_scheme": "equal",
    }
    if training != expected_training:
        raise ValueError(f"Training settings changed: {training}")
    expected_pagtn = {
        "num_layers": 3, "hidden_features": 256, "dropout": 0.2,
        "learning_rate": 0.0003, "step_size": 70, "gamma": 0.5,
        "loss": "MSE",
    }
    expected_deep = {
        "num_layers": 8, "hidden_dim": 200, "dropout": 0.2,
        "learning_rate": 0.0003, "scheduler": "CosineAnnealingWarmRestarts",
        "scheduler_T0": 200, "loss": "SmoothL1",
    }
    if payload.get("pagtn") != expected_pagtn or payload.get("deepgcn") != expected_deep:
        raise ValueError("Backbone settings changed from frozen candidate 4")
    return payload


def split_expected_hash(scheme: str) -> str:
    if scheme == "primary":
        return PRIMARY_SPLIT_SHA256
    if scheme == "morgan_cluster":
        return MORGAN_SPLIT_SHA256
    raise ValueError(f"Unknown split scheme {scheme!r}")


def run_key(backbone: str, scheme: str, mode: str, fold: int, seed: int,
            task: str | None = None) -> str:
    if backbone not in {"pagtn", "deepgcn"}:
        raise ValueError("Unknown backbone")
    if scheme not in SPLIT_SCHEMES or mode not in {"mtl", "stl"}:
        raise ValueError("Unknown split scheme or learning mode")
    if not 0 <= fold < 5 or seed not in FINAL_SEEDS:
        raise ValueError("Invalid fold or seed")
    if mode == "stl":
        if task not in INTERNAL_TASK_ORDER:
            raise ValueError("STL requires an internal task name")
        target = task
    else:
        if task is not None:
            raise ValueError("MTL cannot specify a task")
        target = "ALL"
    return f"{PROTOCOL_TAG}_{scheme}_{backbone}_{mode}_{target}_F{fold}_S{seed}"
