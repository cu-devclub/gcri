"""Immutable protocol constants for corrected PAGTN leave-one-task-out CV."""

from __future__ import annotations

TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)
DISPLAY_ORDER = (
    "NP-KV", "SP-KV", "MP-KV", "P-KV",
    "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN",
)
TASK_WEIGHTS = (8.9, 1.7, 3.0, 1.0, 2.3, 3.1, 20.3, 24.4)

SEED = 72
BATCH_SIZE = 32
NUM_WORKERS = 8
MAX_EPOCHS = 200
MIN_EPOCHS = 50
PATIENCE = 30
MIN_DELTA = 0.001

PROTOCOL = "pagtn_leave_one_task_out_outer_test_cv_v2"
SPLIT_SCHEMA = "gcri_pagtn_outer_test_cv_v1"
FROZEN_CONFIG_SCHEMA = "gcri_pagtn_first30_complete_frozen_v1"
FULL_REFERENCE_PROTOCOL = "gcri_pagtn_outer_test_cv_first30_v2"

DATASET_SHA256 = "b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b"
SPLIT_SHA256 = "03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0"
FROZEN_MANIFEST_SHA256 = "d40092665522a1a01d16fdc91fe183fabbf04822de9ef155a615f8119b8bc6ac"
REFERENCE_TRAINER_SHA256 = "f3d3c19b24d757fe1fa408fda919708a49706d582f506330d595fd281a7959f8"
REFERENCE_MODEL_SHA256 = "f0fbbf04fcf8d90a37349c1169c53103373d4b38dc5dfa12791e94478d6ab1df"
REFERENCE_DATAMODULE_SHA256 = "63a67743916e5c6aded93ec9a778ffb9a3a84e70da750104f1cf6973e6ab05ee"

EXPECTED_SELECTED_PARAMS = {
    "dropout": 0.1,
    "gamma": 0.3,
    "hidden_features": 1024,
    "learning_rate": 0.0003,
    "num_layers": 3,
    "step_size": 70,
    "task_weight_scheme": "balanced",
}
EXPECTED_SELECTED_TRIAL = 19
EXPECTED_SELECTED_VALUE = 25.87502670288086


def task_index(task: str) -> int:
    return TASK_ORDER.index(task)


def active_weights(omitted_task: str) -> tuple[float, ...]:
    if omitted_task not in TASK_ORDER:
        raise ValueError(f"Unknown endpoint: {omitted_task}")
    values = list(TASK_WEIGHTS)
    values[task_index(omitted_task)] = 0.0
    return tuple(values)
