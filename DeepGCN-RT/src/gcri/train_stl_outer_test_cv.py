#!/usr/bin/env python
"""Train one matched DeepGCN-STL endpoint/fold with an untouched outer test."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wandb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader

from models import GCNModelWithEdgeAFPreadout
from outer_test_cv_common import (
    DISPLAY_TASK_ORDER, SPLIT_SCHEMA, TRAINING_PROTOCOL, IndexedGraphDataset,
    collate_indexed, load_stl_outer_test_data, sha256, validate_stl_tuning_manifest,
)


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


def make_loaders(data: dict, batch_size: int, seed: int):
    generator = torch.Generator().manual_seed(seed)
    loaders = {}
    for name, ids, shuffle in (
        ("train", data["inner_train_ids"], True),
        ("valid", data["inner_valid_ids"], False),
        ("test", data["outer_test_ids"], False),
    ):
        loaders[name] = DataLoader(
            IndexedGraphDataset(data["graphs"], data["labels"], ids),
            batch_size=batch_size, shuffle=shuffle, collate_fn=collate_indexed,
            num_workers=0, generator=generator if shuffle else None,
        )
    return loaders, generator


def evaluate(model, loader, device, loss_fn):
    model.eval()
    total, labels, predictions, row_ids = 0.0, [], [], []
    with torch.no_grad():
        for graph, label, batch_row_ids in loader:
            graph, label = graph.to(device), label.to(device).reshape(-1, 1)
            prediction = model(graph)
            total += loss_fn(prediction, label).item() * len(label)
            labels.extend(label.cpu().numpy().reshape(-1).tolist())
            predictions.extend(prediction.cpu().numpy().reshape(-1).tolist())
            row_ids.extend(batch_row_ids.numpy().tolist())
    return total / len(labels), np.asarray(labels), np.asarray(predictions), row_ids


def atomic_torch_save(payload: dict, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def restore_rng(state: dict, generator: torch.Generator) -> None:
    random.setstate(state["python_random_state"])
    np.random.set_state(state["numpy_random_state"])
    torch.set_rng_state(state["torch_random_state"].cpu())
    if state["cuda_random_state"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([item.cpu() for item in state["cuda_random_state"]])
    generator.set_state(state["train_generator_state"].cpu())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=DISPLAY_TASK_ORDER)
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--pagtn-root", type=Path, default=Path("../PAGTN"))
    parser.add_argument("--cache-root", type=Path, default=Path("data/processed/gcri_graphs"))
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument(
        "--tuning-manifest", type=Path,
        default=Path("outputs/deepgcn_noprune_v2/stl/tuning/finalized_manifest.json"),
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=Path("outputs/deepgcn_outer_test_cv_noprune_v2/stl"),
    )
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--gru-steps", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--rollover-seconds", type=int, default=39600)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--wandb-project", default="GCRI-DeepGCN-STL-OuterTest-CV-NoPrune-V2")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-dir", type=Path, default=Path("wandb"))
    parser.add_argument("--run-attempt", default="v1")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_attempt):
        raise ValueError("--run-attempt contains unsupported characters")
    if args.rollover_seconds <= 0:
        raise ValueError("--rollover-seconds must be positive")

    manifest_path = args.tuning_manifest.resolve()
    manifest, selected, params = validate_stl_tuning_manifest(manifest_path, args.task)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    seed_everything(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    data = load_stl_outer_test_data(
        args.pagtn_root, args.cache_root, args.split, args.task, args.fold
    )
    loaders, train_generator = make_loaders(data, int(params["batch_size"]), args.seed)
    model = GCNModelWithEdgeAFPreadout(
        node_in_dim=int(data["manifest"]["node_dim"]),
        edge_in_dim=int(data["manifest"]["edge_dim"]),
        hidden_feats=[int(params["hidden_dim"])] * int(params["num_layers"]),
        output_norm="none", gru_out_layer=args.gru_steps, update_func="no_relu",
        dropout=float(params["dropout"]), residual=True,
    ).to(device)
    loss_fn = nn.SmoothL1Loss(reduction="mean")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(params["learning_rate"]),
        weight_decay=float(params["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=200)

    output_dir = args.output_root.resolve() / args.task / f"fold{args.fold}"
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "outer_test_metrics.json"
    predictions_path = output_dir / "outer_test_predictions.csv"
    if metrics_path.is_file() and predictions_path.is_file():
        print(f"DeepGCN-STL {args.task} fold {args.fold} is complete; preserving outputs")
        return
    best_checkpoint = output_dir / "best_model_weight.pth"
    resume_checkpoint = output_dir / "last_state.pth"
    tuning_hash = sha256(manifest_path)
    start_epoch, best, best_epoch, stale, history = 0, float("inf"), -1, 0, []
    resume_state = None
    if resume_checkpoint.is_file():
        resume_state = torch.load(resume_checkpoint, map_location=device, weights_only=False)
        expected = {
            "format_version": 2, "task": args.task, "fold": args.fold, "params": params,
            "csv_sha256": data["manifest"]["csv_sha256"],
            "split_sha256": data["split_sha256"],
            "tuning_manifest_sha256": tuning_hash,
        }
        mismatches = {key: (resume_state.get(key), value) for key, value in expected.items()
                      if resume_state.get(key) != value}
        if mismatches:
            raise RuntimeError(f"Resume provenance mismatch: {mismatches}")
        model.load_state_dict(resume_state["model_state"])
        optimizer.load_state_dict(resume_state["optimizer_state"])
        scheduler.load_state_dict(resume_state["scheduler_state"])
        start_epoch, best, best_epoch, stale, history = (
            int(resume_state["next_epoch"]), float(resume_state["best"]),
            int(resume_state["best_epoch"]), int(resume_state["stale"]),
            list(resume_state["history"]),
        )
        if best_epoch >= 0 and not best_checkpoint.is_file():
            raise RuntimeError("Resume state exists but best checkpoint is absent")

    config = {
        "protocol": TRAINING_PROTOCOL, "split_schema": SPLIT_SCHEMA,
        "model": "DeepGCN-STL matched", "task": args.task, "fold": args.fold,
        "seed": args.seed, "params": params,
        "inner_train_rows": len(data["inner_train_ids"]),
        "inner_validation_rows": len(data["inner_valid_ids"]),
        "outer_test_rows": len(data["outer_test_ids"]),
        "outer_test_used_for_model_selection": False,
        "dataset_sha256": data["manifest"]["csv_sha256"],
        "split": str(data["split_path"]), "split_sha256": data["split_sha256"],
        "tuning_manifest": str(manifest_path), "tuning_manifest_sha256": tuning_hash,
        "selected_study": selected["study_name"], "selected_trial": selected["best_trial"],
        "tuning_complete_trials": selected["trial_counts"]["COMPLETE"],
        "tuning_pruner": manifest["pruner"], "fresh_initialization": start_epoch == 0,
        "resumed": resume_state is not None, "start_epoch": start_epoch,
        "max_epochs": args.epochs, "min_epochs": args.min_epochs,
        "patience": args.patience, "min_delta": args.min_delta,
        "upstream_commit": Path("UPSTREAM_COMMIT").read_text().strip(),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    args.wandb_dir.resolve().mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=args.wandb_project, entity=args.wandb_entity,
        name=f"deepgcn-stl-{args.task.lower()}-outer-fold{args.fold}-seed{args.seed}-{args.run_attempt}",
        id=f"deepgcn-stl-{args.task.lower()}-outer-v2-fold{args.fold}-seed{args.seed}-{args.run_attempt}",
        resume="never", group=f"DeepGCN-STL-{args.task}-OuterTest-CV-NoPrune-V2-seed72",
        job_type="outer-test-cross-validation", dir=str(args.wandb_dir.resolve()),
        reinit=True, settings=wandb.Settings(init_timeout=300),
        tags=["DeepGCN-STL-matched", args.task, "outer-test-cv", "no-pruning-v2", args.run_attempt],
        config=config,
    )
    if run.settings.mode != "online":
        run.finish(exit_code=1)
        raise RuntimeError("W&B did not initialize in online mode")
    config.update({"wandb_mode": run.settings.mode, "wandb_run_id": run.id,
                   "wandb_run_url": run.url, "wandb_project": args.wandb_project})
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if resume_state is not None:
        restore_rng(resume_state, train_generator)

    allocation_started = time.monotonic()
    try:
        for epoch in range(start_epoch, args.epochs):
            started = time.time()
            model.train()
            total, seen = 0.0, 0
            for graph, label, _ in loaders["train"]:
                graph, label = graph.to(device), label.to(device).reshape(-1, 1)
                loss = loss_fn(model(graph), label)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(label)
                seen += len(label)
            scheduler.step()
            inner_loss, inner_y, inner_pred, _ = evaluate(model, loaders["valid"], device, loss_fn)
            inner_mae = float(mean_absolute_error(inner_y, inner_pred))
            row = {
                "epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": total / seen, "inner_validation_loss": inner_loss,
                "inner_validation_mae": inner_mae, "seconds": time.time() - started,
            }
            if device.type == "cuda":
                row["max_gpu_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
            history.append(row)
            print(json.dumps(row), flush=True)
            run.log(row, step=epoch)
            if inner_mae < best - args.min_delta:
                best, best_epoch, stale = inner_mae, epoch, 0
                torch.save(model.state_dict(), best_checkpoint)
            else:
                stale += 1
            atomic_torch_save({
                "format_version": 2, "task": args.task, "fold": args.fold, "params": params,
                "next_epoch": epoch + 1, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "train_generator_state": train_generator.get_state(),
                "best": best, "best_epoch": best_epoch, "stale": stale, "history": history,
                "python_random_state": random.getstate(), "numpy_random_state": np.random.get_state(),
                "torch_random_state": torch.get_rng_state(),
                "cuda_random_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "csv_sha256": data["manifest"]["csv_sha256"],
                "split_sha256": data["split_sha256"],
                "tuning_manifest_sha256": tuning_hash,
            }, resume_checkpoint)
            if epoch + 1 >= args.min_epochs and stale >= args.patience:
                break
            if (epoch + 1 < args.epochs and time.monotonic() - allocation_started
                    + max(row["seconds"], 300.0) >= args.rollover_seconds):
                pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
                run.summary.update({"status": "ROLLED_OVER", "resume_next_epoch": epoch + 1})
                run.finish(exit_code=0)
                print(json.dumps({"status": "ROLLED_OVER", "task": args.task,
                                  "fold": args.fold, "resume_next_epoch": epoch + 1}))
                return

        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        model.load_state_dict(torch.load(best_checkpoint, map_location=device, weights_only=True))
        inner_loss, inner_y, inner_pred, _ = evaluate(model, loaders["valid"], device, loss_fn)
        inner_metrics = {
            "n": int(len(inner_y)), "smooth_l1": float(inner_loss),
            "mae": float(mean_absolute_error(inner_y, inner_pred)),
            "rmse": float(mean_squared_error(inner_y, inner_pred) ** 0.5),
            "r2": float(r2_score(inner_y, inner_pred)) if len(inner_y) > 1 else None,
        }
        (output_dir / "inner_validation_metrics.json").write_text(
            json.dumps(inner_metrics, indent=2) + "\n", encoding="utf-8"
        )
        outer_loss, outer_y, outer_pred, outer_ids = evaluate(model, loaders["test"], device, loss_fn)
        source = pd.read_csv(data["csv_path"]).iloc[outer_ids].copy()
        source.insert(0, "row_id", outer_ids)
        source.insert(0, "partition", "outer_test")
        source.insert(0, "fold", args.fold)
        source.insert(0, "task", args.task)
        source["prediction"] = outer_pred
        source["residual"] = source["ri"] - source["prediction"]
        source["absolute_error"] = source["residual"].abs()
        source.to_csv(predictions_path, index=False)
        outer_metrics = {
            "n": int(len(outer_y)), "smooth_l1": float(outer_loss),
            "mae": float(mean_absolute_error(outer_y, outer_pred)),
            "rmse": float(mean_squared_error(outer_y, outer_pred) ** 0.5),
            "r2": float(r2_score(outer_y, outer_pred)) if len(outer_y) > 1 else None,
        }
        payload = {
            "protocol": TRAINING_PROTOCOL, "split_schema": SPLIT_SCHEMA,
            "task": args.task, "fold": args.fold, "best_epoch": best_epoch,
            "best_inner_validation_mae": best, "inner_validation": inner_metrics,
            "outer_test": outer_metrics, "outer_test_used_for_model_selection": False,
            "dataset_sha256": data["manifest"]["csv_sha256"],
            "split_sha256": data["split_sha256"], "tuning_manifest_sha256": tuning_hash,
        }
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        run.log({"outer_test/mae": outer_metrics["mae"]})
        run.summary.update({"status": "COMPLETE", "best_epoch": best_epoch,
                            "best_inner_validation_mae": best,
                            "outer_test_mae": outer_metrics["mae"]})
        run.finish()
        print(json.dumps(payload, indent=2))
    except BaseException:
        run.finish(exit_code=1)
        raise


if __name__ == "__main__":
    main()
