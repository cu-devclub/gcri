"""Immutable definitions for the reviewer-response nested comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


PROTOCOL_TAG = "NESTED10_V1"
SCHEMA = "gcri_nested_10candidate_v1"
TARGET_COMPLETE = 10
SEED = 72
FINAL_SEEDS = (72, 172, 272)
INTERNAL_TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)
DISPLAY_TASK_ORDER = (
    "NP-KV", "SNP-KV", "MP-KV", "P-KV",
    "NP-VAN", "SNP-VAN", "MP-VAN", "P-VAN",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_candidates(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"Expected candidate schema {SCHEMA!r}")
    if payload.get("candidate_count") != TARGET_COMPLETE:
        raise ValueError("Candidate count differs from the frozen target")
    if payload.get("seed") != SEED:
        raise ValueError("Candidate seed differs from the frozen protocol")
    for backbone in ("pagtn", "deepgcn"):
        candidates = payload.get(backbone)
        if not isinstance(candidates, list) or len(candidates) != TARGET_COMPLETE:
            raise ValueError(f"{backbone}: expected exactly 10 candidates")
        ids = [candidate.get("candidate_id") for candidate in candidates]
        if ids != list(range(TARGET_COMPLETE)):
            raise ValueError(f"{backbone}: candidate IDs must be 0..9 in order")
        canonical = [
            json.dumps(candidate, sort_keys=True, separators=(",", ":"))
            for candidate in candidates
        ]
        if len(set(canonical)) != TARGET_COMPLETE:
            raise ValueError(f"{backbone}: duplicate candidates")
        schemes = [candidate["task_weight_scheme"] for candidate in candidates]
        if schemes.count("equal") != 5 or schemes.count("balanced") != 5:
            raise ValueError(f"{backbone}: task weights are not balanced 5/5")
    return payload


def parameters(candidate: dict[str, Any], mode: str) -> dict[str, Any]:
    if mode not in {"mtl", "stl"}:
        raise ValueError(f"Unknown mode {mode!r}")
    excluded = {"candidate_id"}
    if mode == "stl":
        excluded.add("task_weight_scheme")
    return {key: value for key, value in candidate.items() if key not in excluded}


def study_name(backbone: str, mode: str, fold: int, task: str | None = None) -> str:
    if backbone not in {"PAGTN", "DEEPGCN"} or mode not in {"MTL", "STL"}:
        raise ValueError("Invalid backbone or mode")
    if not 0 <= fold < 5:
        raise ValueError("Fold must be in 0..4")
    if mode == "STL":
        if task not in INTERNAL_TASK_ORDER:
            raise ValueError("STL requires an internal task identifier")
        return f"GCRI_{backbone}_{mode}_{task}_F{fold}_{PROTOCOL_TAG}"
    if task is not None:
        raise ValueError("MTL study must not specify a task")
    return f"GCRI_{backbone}_{mode}_F{fold}_{PROTOCOL_TAG}"

