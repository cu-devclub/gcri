#!/usr/bin/env python3
"""Refit the archived external-panel PAGTN configurations on the screened split."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import train_pagtn as base

SEED = 72
MODEL_PARAMETERS = {
    "num_layers", "hidden_features", "dropout", "learning_rate", "step_size", "gamma",
}
HISTORICAL_COMPLETIONS = {
    "MTL": "outputs/final_mtl8_90_10_no_external_duplicates/TRAINING_COMPLETE.json",
    "STL": "outputs/final_stl8_90_10_no_external_duplicates/P-VAN/TRAINING_COMPLETE.json",
}
HISTORICAL_TUNING_POOL_SHA256 = (
    "b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b"
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "initialize", "probe", "status", "fit"))
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[2],
        help="PAGTN project root",
    )
    parser.add_argument("--mode", choices=base.MODES)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--allocation-seconds", type=int, default=28200)
    parser.add_argument("--wandb-project", default="GCRI-PAGTN-Polar-External-Frozen-V1")
    args = parser.parse_args()
    if args.command == "fit" and not args.mode:
        parser.error("fit requires --mode")
    if args.num_workers < 0 or args.allocation_seconds <= 0:
        parser.error("--num-workers must be nonnegative and --allocation-seconds must be positive")

    args.project = args.project.resolve()
    data = args.project / "data"
    screened = data / "polar_external_v1"
    args.csv = screened / "development.csv"
    args.split = screened / "development_90_10.json"
    args.features = data / "featurized" / "multi_task_8RI_NIST_midpolar_no_external_duplicates"
    args.feature_row_map = screened / "archived_feature_row_map.csv"
    args.feature_archive_csv = data / "multi_task_8RI_NIST_midpolar_no_external_duplicates.csv"
    args.pagtn_source = args.project / "src"
    # The shared validator uses this file for its standard input checks. None of
    # its candidates are fitted or used to obtain the configurations here.
    args.candidates = args.pagtn_source / "nested_review_v1" / "candidates.json"
    args.run_root = (args.run_root or args.project / "outputs" / "polar_external_frozen_v1").resolve()
    return args


def load_frozen_protocol(args):
    protocol, _, ids = base.load_protocol(args)
    archive_files = {mode: args.project / path for mode, path in HISTORICAL_COMPLETIONS.items()}
    archived = {mode: base.read_json(path) for mode, path in archive_files.items()}

    if archived["STL"]["task"] != base.POLAR_TASK:
        raise ValueError("The archived STL completion is not for the selected polar endpoint")
    if any(
        event["dataset_sha256"] != protocol["hashes"]["feature_archive_csv"]
        or event["split_cache"] != "data/splits/mtl8_no_external_duplicates_90_10_seed72.json"
        for event in archived.values()
    ):
        raise ValueError("The archived completions do not describe the expected matched final 90/10 protocol")
    if tuple(archived["MTL"]["task_order"]) != base.TASKS:
        raise ValueError("The archived MTL task order is incompatible")

    configurations = {}
    for mode, event in archived.items():
        params = event["selected_hyperparameters"]
        fields = MODEL_PARAMETERS | ({"task_weight_scheme"} if mode == "MTL" else set())
        if set(params) != fields:
            raise ValueError(f"Unexpected archived hyperparameter schema for {mode}")
        configurations[mode] = {"candidate_id": event["selected_optuna_trial"], **params}
    weights = archived["MTL"]["task_weights"]
    if (
        configurations["MTL"]["task_weight_scheme"] != "balanced"
        or len(weights) != len(base.TASKS)
        or not all(math.isfinite(weight) and weight > 0 for weight in weights)
    ):
        raise ValueError("The archived MTL weights are invalid")

    protocol.pop("candidate_ids")
    protocol["hashes"].pop("candidates")
    protocol["hashes"].update({
        "frozen_runner": base.sha256(Path(__file__)),
        "historical_mtl_completion": base.sha256(archive_files["MTL"]),
        "historical_stl_completion": base.sha256(archive_files["STL"]),
        "screening_provenance": base.sha256(args.csv.with_name("preparation_provenance.json")),
    })
    protocol["protocol"] = "polar_external_frozen_v1"
    protocol["seed"] = SEED
    protocol.pop("seeds")
    protocol.pop("training")
    protocol["training_by_mode"] = {
        mode: {**base.TRAINING, "min_epochs": config["step_size"] + 30}
        for mode, config in configurations.items()
    }
    protocol["balanced_weights"] = weights
    protocol["archived_configurations"] = configurations
    protocol["configuration_provenance"] = {
        "description": "Frozen historical hyperparameters followed by fresh-weight fits on the screened 90/10 split.",
        "historical_tuning_dataset_sha256": HISTORICAL_TUNING_POOL_SHA256,
        "historical_tuning_split": "80/20 split of the original development pool",
        "historical_tuning_included_matching_literature_structures": True,
        "new_hyperparameter_search": False,
        "external_measurements_used_for_training_or_checkpoint_selection": False,
        "historical_checkpoint_weights_reused": False,
        "historical_completion_files": HISTORICAL_COMPLETIONS,
    }
    return protocol, configurations, ids


def probe(args, protocol, configurations, ids):
    import torch
    from pytorch_lightning import Trainer, seed_everything

    torch.set_num_threads(2)
    modes = (args.mode,) if args.mode else base.MODES
    for mode in modes:
        args.mode = mode
        args.num_workers = 0
        seed_everything(SEED, workers=True)
        train_ids, val_ids = (partition[:base.TRAINING["batch_size"]] for partition in ids[mode])
        train_loader, val_loader = base.graph_loaders(args, train_ids, val_ids, preload=True)
        model = base.build_model(mode, configurations[mode], protocol).eval()
        graph, target, *_ = next(iter(val_loader))
        with torch.inference_mode():
            prediction = model(graph)
        if prediction.shape != target.shape or not torch.isfinite(prediction).all():
            raise RuntimeError(f"Unexpected predictions in the {mode} CPU probe")
        with TemporaryDirectory(prefix="pagtn-polar-frozen-probe-") as temporary:
            trainer = Trainer(
                accelerator="cpu", devices=1, max_epochs=1, num_sanity_val_steps=0,
                limit_train_batches=1, limit_val_batches=1, logger=False, enable_checkpointing=False,
                enable_progress_bar=False, enable_model_summary=False, default_root_dir=temporary,
            )
            trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        monitor = "val_mae_avg" if mode == "MTL" else "val_mae"
        metric = trainer.callback_metrics.get(monitor)
        if trainer.global_step != 1 or metric is None or not torch.isfinite(metric):
            raise RuntimeError(f"The {mode} CPU training and validation probe failed")
        print(f"{mode} frozen CPU probe passed: shape {list(prediction.shape)}, one fit/validation batch")


def get_status(root, protocol, configurations):
    status = {}
    for mode, config in configurations.items():
        folder = root / "fits" / mode.lower() / f"seed_{SEED}"
        result_path = folder / "result.json"
        if not result_path.exists():
            status[mode] = "resumable" if (folder / "last.ckpt").is_file() else "pending"
            continue
        result = base.candidate_result(folder, protocol, mode, config["candidate_id"])
        if base.sha256(folder / result["best_checkpoint"]) != result["best_checkpoint_sha256"]:
            raise ValueError(f"The frozen {mode} best-checkpoint hash does not match")
        status[mode] = "complete"
    return status


def main():
    args = parse_args()
    protocol, configurations, ids = load_frozen_protocol(args)
    if args.command == "preflight":
        print(json.dumps(protocol, indent=2))
        return
    if args.command == "probe":
        base.prepare_sources(args.pagtn_source)
        probe(args, protocol, configurations, ids)
        return

    root = args.run_root
    manifest = root / "protocol.json"
    if args.command == "initialize":
        root.mkdir(parents=True, exist_ok=True)
        with base.exclusive_run(root):
            if not manifest.is_file():
                base.write_json(manifest, protocol)
    if not manifest.is_file() or base.read_json(manifest) != protocol:
        raise ValueError(f"Initialize an isolated matching frozen protocol at {manifest}")
    if args.command in {"initialize", "status"}:
        print(json.dumps(get_status(root, protocol, configurations), indent=2))
        return

    with base.exclusive_run(root):
        base.prepare_sources(args.pagtn_source)
        base.TRAINING = protocol["training_by_mode"][args.mode].copy()
        destination = root / "fits" / args.mode.lower() / f"seed_{SEED}"
        base.train(args, protocol, ids, configurations[args.mode], destination, SEED)


if __name__ == "__main__":
    main()
