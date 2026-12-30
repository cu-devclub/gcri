#!/usr/bin/env python
"""Run one queued DeepGCN--RT candidate for the strict nested comparison."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import dgl
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import wandb
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
DEEP_SRC = HERE.parent
sys.path[:0] = [
    str(DEEP_SRC / "gcri"), str(DEEP_SRC / "gcri_mtl"), str(DEEP_SRC), str(HERE)
]

from gcri_data import IndexedGraphDataset, collate_indexed, task_paths  # noqa: E402
from gcri_mtl import (  # noqa: E402
    TASK_WEIGHT_OPTIONS,
    DeepGCNRTMTL,
    IndexedMTLDataset,
    collate_mtl,
    evaluate as evaluate_mtl,
    masked_weighted_smooth_l1,
    paths as mtl_paths,
    seed_everything,
)
from models import GCNModelWithEdgeAFPreadout  # noqa: E402

from manage_studies import counts, storage_url  # noqa: E402
from protocol import (  # noqa: E402
    INTERNAL_TASK_ORDER,
    TARGET_COMPLETE,
    load_candidates,
    parameters,
    sha256,
    study_name,
)


SEARCH_SPACE = {
    "num_layers": [3, 5, 8, 16],
    "hidden_dim": [64, 128, 200, 256],
    "dropout": [0.1, 0.2, 0.3],
    "learning_rate": [1e-4, 3e-4, 5e-4, 1e-3],
    "weight_decay": [0.0],
    "batch_size": [32],
    "task_weight_scheme": ["equal", "balanced"],
}


class TrialRollover(RuntimeError):
    """Preserve an exact epoch state before the allocation wall-time guard."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("MTL", "STL"), required=True)
    parser.add_argument("--task", choices=INTERNAL_TASK_ORDER)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--study-root", type=Path, required=True)
    parser.add_argument("--pagtn-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--outer-split", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--rollover-seconds", type=int, default=25200)
    parser.add_argument("--wandb-project", default="GCRI-Nested10-V1")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-dir", type=Path, default=Path("wandb"))
    parser.add_argument("--run-attempt", default="v1")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--trials-this-run", type=int, default=1)
    return parser.parse_args()


def study_directory(args: argparse.Namespace) -> Path:
    path = args.study_root.resolve() / "deepgcn" / args.mode.lower() / f"fold_{args.fold}"
    if args.task:
        path /= args.task
    return path


def load_data(args: argparse.Namespace) -> dict:
    split = json.loads(args.outer_split.read_text(encoding="utf-8"))
    fold = split["folds"][args.fold]
    train_ids = list(map(int, fold["inner_train_row_ids"]))
    valid_ids = list(map(int, fold["inner_val_row_ids"]))
    test_ids = list(map(int, fold["outer_test_row_ids"]))
    if set(train_ids) & set(valid_ids) or set(train_ids) & set(test_ids) or set(valid_ids) & set(test_ids):
        raise RuntimeError("Nested split partitions overlap")
    if args.mode == "MTL":
        item = mtl_paths(args.pagtn_root.resolve(), args.cache_root.resolve())
        manifest = json.loads(item["manifest"].read_text())
        if manifest["csv_sha256"] != sha256(item["csv"]):
            raise RuntimeError("MTL cache is stale relative to the combined CSV")
        if split.get("dataset_sha256") != manifest["csv_sha256"]:
            raise RuntimeError("MTL outer split refers to a different dataset")
        if set(train_ids) | set(valid_ids) | set(test_ids) != set(range(manifest["rows"])):
            raise RuntimeError("MTL nested split does not cover the dataset exactly once")
        graphs, tensors = dgl.load_graphs(str(item["graphs"]))
        return {
            "graphs": graphs,
            "labels": tensors["labels"].float(),
            "masks": tensors["masks"].float(),
            "train_ids": train_ids,
            "valid_ids": valid_ids,
            "test_ids": test_ids,
            "manifest": manifest,
            "csv": item["csv"],
        }
    if args.task is None:
        raise ValueError("STL requires --task")
    item = task_paths(args.pagtn_root.resolve(), args.cache_root.resolve(), args.task)
    manifest = json.loads(item["manifest"].read_text())
    if manifest["csv_sha256"] != sha256(item["csv"]):
        raise RuntimeError("STL cache is stale relative to its CSV")
    if split.get("single_task_csv_sha256") != manifest["csv_sha256"]:
        raise RuntimeError("STL outer split refers to a different dataset")
    if set(train_ids) | set(valid_ids) | set(test_ids) != set(range(manifest["rows"])):
        raise RuntimeError("STL nested split does not cover the endpoint exactly once")
    graphs, tensors = dgl.load_graphs(str(item["graphs"]))
    return {
        "graphs": graphs,
        "labels": tensors["labels"].float(),
        "train_ids": train_ids,
        "valid_ids": valid_ids,
        "test_ids": test_ids,
        "manifest": manifest,
        "csv": item["csv"],
    }


def loaders(args: argparse.Namespace, data: dict, batch_size: int):
    generator = torch.Generator().manual_seed(args.seed)
    if args.mode == "MTL":
        train_ds = IndexedMTLDataset(data["graphs"], data["labels"], data["masks"], data["train_ids"])
        valid_ds = IndexedMTLDataset(data["graphs"], data["labels"], data["masks"], data["valid_ids"])
        collate = collate_mtl
    else:
        train_ds = IndexedGraphDataset(data["graphs"], data["labels"], data["train_ids"])
        valid_ds = IndexedGraphDataset(data["graphs"], data["labels"], data["valid_ids"])
        collate = collate_indexed
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate,
                   num_workers=0, generator=generator),
        DataLoader(valid_ds, batch_size=batch_size, shuffle=False, collate_fn=collate,
                   num_workers=0),
        generator,
    )


def atomic_save(payload: dict, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def evaluate_stl(model, loader, device, loss_fn) -> tuple[float, float]:
    model.eval()
    total_loss, count = 0.0, 0
    labels, predictions = [], []
    with torch.no_grad():
        for graph, label, _ in loader:
            graph = graph.to(device)
            label = label.to(device).reshape(-1, 1)
            prediction = model(graph)
            total_loss += loss_fn(prediction, label).item() * len(label)
            count += len(label)
            labels.append(label.cpu())
            predictions.append(prediction.cpu())
    y = torch.cat(labels).reshape(-1)
    p = torch.cat(predictions).reshape(-1)
    return total_loss / count, float(torch.mean(torch.abs(y - p)).item())


def suggest(trial: optuna.Trial, mode: str) -> dict:
    names = tuple(SEARCH_SPACE) if mode == "MTL" else tuple(SEARCH_SPACE)[:-1]
    return {name: trial.suggest_categorical(name, SEARCH_SPACE[name]) for name in names}


def objective(
    trial: optuna.Trial, args: argparse.Namespace, data: dict,
    candidate_payload: dict, device: torch.device,
) -> float:
    params = suggest(trial, args.mode)
    candidate_id = int(trial.user_attrs["candidate_id"])
    expected = parameters(candidate_payload["deepgcn"][candidate_id], args.mode.lower())
    if params != expected:
        raise RuntimeError(f"Queued candidate mismatch: {params} != {expected}")
    seed_everything(args.seed)
    train_loader, valid_loader, train_generator = loaders(args, data, params["batch_size"])
    if args.mode == "MTL":
        model = DeepGCNRTMTL(
            node_in_dim=data["manifest"]["node_dim"],
            edge_in_dim=data["manifest"]["edge_dim"],
            hidden_dim=params["hidden_dim"], num_layers=params["num_layers"],
            dropout=params["dropout"],
        ).to(device)
        weights = torch.tensor(TASK_WEIGHT_OPTIONS[params["task_weight_scheme"]], device=device)
        loss_fn = None
    else:
        model = GCNModelWithEdgeAFPreadout(
            node_in_dim=data["manifest"]["node_dim"],
            edge_in_dim=data["manifest"]["edge_dim"],
            hidden_feats=[params["hidden_dim"]] * params["num_layers"],
            output_norm="none", gru_out_layer=2, update_func="no_relu",
            dropout=params["dropout"], residual=True,
        ).to(device)
        weights = None
        loss_fn = nn.SmoothL1Loss(reduction="mean")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=200)
    directory = study_directory(args)
    trial_dir = directory / "checkpoints" / f"trial_{trial.number}"
    trial_dir.mkdir(parents=True, exist_ok=False)
    best_path = trial_dir / "best_model_weight.pth"
    last_path = trial_dir / "last_state.pth"
    start_epoch, best, best_epoch, stale, history = 0, float("inf"), -1, 0, []
    resume_source = trial.user_attrs.get("resume_checkpoint")
    if resume_source:
        state = torch.load(resume_source, map_location=device, weights_only=False)
        if state["params"] != params or state["outer_split_sha256"] != sha256(args.outer_split):
            raise RuntimeError("Resume checkpoint identity mismatch")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        start_epoch = int(state["next_epoch"])
        best, best_epoch, stale = float(state["best"]), int(state["best_epoch"]), int(state["stale"])
        history = list(state["history"])
        random.setstate(state["python_random_state"])
        np.random.set_state(state["numpy_random_state"])
        torch.set_rng_state(state["torch_random_state"].cpu())
        if state["cuda_random_state"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_random_state"]])
        train_generator.set_state(state["train_generator_state"].cpu())
    args.wandb_dir.resolve().mkdir(parents=True, exist_ok=True)
    name = study_name("DEEPGCN", args.mode, args.fold, args.task)
    run = wandb.init(
        project=args.wandb_project, entity=args.wandb_entity,
        name=f"{name}-candidate{candidate_id}-trial{trial.number}", group=name,
        job_type="nested-candidate-selection", dir=str(args.wandb_dir.resolve()),
        reinit=True, settings=wandb.Settings(init_timeout=300),
        tags=["DeepGCN-RT", args.mode, f"fold-{args.fold}", "nested10-v1"],
        config={
            "candidate_id": candidate_id, "params": params, "fold": args.fold,
            "task": args.task, "seed": args.seed,
            "outer_split": str(args.outer_split.resolve()),
            "outer_split_sha256": sha256(args.outer_split),
            "candidate_file_sha256": sha256(args.candidates),
            "outer_test_used_for_selection": False, "pruner": "NopPruner",
            "max_epochs": args.max_epochs, "min_epochs": args.min_epochs,
            "patience": args.patience, "min_delta": args.min_delta,
            "resume_checkpoint": resume_source,
        },
    )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    try:
        for epoch in range(start_epoch, args.max_epochs):
            epoch_started = time.monotonic()
            model.train()
            train_loss_sum, seen = 0.0, 0
            for batch in train_loader:
                if args.mode == "MTL":
                    graph, target, mask, _ = batch
                    graph, target, mask = graph.to(device), target.to(device), mask.to(device)
                    prediction = model(graph)
                    loss = masked_weighted_smooth_l1(prediction, target, mask, weights)
                    batch_size = len(target)
                else:
                    graph, target, _ = batch
                    graph = graph.to(device)
                    target = target.to(device).reshape(-1, 1)
                    prediction = model(graph)
                    loss = loss_fn(prediction, target)
                    batch_size = len(target)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                train_loss_sum += loss.item() * batch_size
                seen += batch_size
            scheduler.step()
            if args.mode == "MTL":
                validation = evaluate_mtl(model, valid_loader, device, weights)
                validation_loss = validation["loss"]
                value = validation["macro_mae"]
            else:
                validation_loss, value = evaluate_stl(model, valid_loader, device, loss_fn)
            row = {
                "epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss_sum / seen,
                "validation_loss": validation_loss,
                "validation_mae": value,
                "seconds": time.monotonic() - epoch_started,
            }
            history.append(row)
            print(json.dumps({"candidate_id": candidate_id, **params, **row}), flush=True)
            run.log(row, step=epoch)
            trial.report(value, epoch)
            if value < best - args.min_delta:
                best, best_epoch, stale = value, epoch, 0
                torch.save(model.state_dict(), best_path)
            else:
                stale += 1
            state = {
                "format_version": 1, "params": params, "candidate_id": candidate_id,
                "next_epoch": epoch + 1, "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(), "scheduler_state": scheduler.state_dict(),
                "train_generator_state": train_generator.get_state(), "best": best,
                "best_epoch": best_epoch, "stale": stale, "history": history,
                "python_random_state": random.getstate(), "numpy_random_state": np.random.get_state(),
                "torch_random_state": torch.get_rng_state(),
                "cuda_random_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "outer_split_sha256": sha256(args.outer_split),
                "candidate_file_sha256": sha256(args.candidates),
                "max_gpu_memory_allocated_bytes": (
                    int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                ),
            }
            atomic_save(state, last_path)
            trial.set_user_attr("resume_checkpoint", str(last_path.resolve()))
            if epoch + 1 >= args.min_epochs and stale >= args.patience:
                break
            elapsed = time.monotonic() - started
            if (epoch + 1 < args.max_epochs
                    and elapsed + max(row["seconds"], 300.0) >= args.rollover_seconds):
                run.summary.update({"status": "rolled_over", "resume_next_epoch": epoch + 1})
                raise TrialRollover(f"Continue from {last_path} at epoch {epoch + 1}")
        pd.DataFrame(history).to_csv(trial_dir / "history.csv", index=False)
        if not best_path.is_file() or not last_path.is_file():
            raise RuntimeError("Best or resumable checkpoint is absent")
        manifest = {
            "candidate_id": candidate_id, "params": params, "objective": best,
            "best_epoch": best_epoch, "best_checkpoint": str(best_path.resolve()),
            "resume_checkpoint": str(last_path.resolve()),
            "elapsed_seconds": time.monotonic() - started,
            "max_gpu_memory_allocated_bytes": state["max_gpu_memory_allocated_bytes"],
            "outer_split_sha256": sha256(args.outer_split),
            "candidate_file_sha256": sha256(args.candidates),
            "outer_test_used_for_selection": False,
        }
        (trial_dir / "trial_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        trial.set_user_attr("best_checkpoint", str(best_path.resolve()))
        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("elapsed_seconds", manifest["elapsed_seconds"])
        trial.set_user_attr("max_gpu_memory_allocated_bytes", manifest["max_gpu_memory_allocated_bytes"])
        run.summary.update(manifest)
        return best
    finally:
        run.finish()


def main() -> None:
    args = parse_args()
    if args.mode == "STL" and args.task is None:
        raise ValueError("STL requires --task")
    if args.mode == "MTL" and args.task is not None:
        raise ValueError("MTL must not specify --task")
    if args.rollover_seconds <= 0:
        raise ValueError("--rollover-seconds must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    payload = load_candidates(args.candidates.resolve())
    directory = study_directory(args)
    database = directory / "study.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(f"Initialize the isolated study first: {database}")
    name = study_name("DEEPGCN", args.mode, args.fold, args.task)
    study = optuna.load_study(study_name=name, storage=storage_url(database))
    state_counts = counts(study)
    if state_counts["RUNNING"]:
        raise RuntimeError(f"Study already contains a RUNNING trial: {state_counts}")
    if state_counts["COMPLETE"] >= TARGET_COMPLETE:
        print(f"{name} is already complete")
        return
    if not state_counts["WAITING"]:
        raise RuntimeError("No queued candidate remains; run the repair helper")
    data = load_data(args)
    if args.trials_this_run <= 0:
        raise ValueError("--trials-this-run must be positive")
    study.optimize(
        lambda trial: objective(trial, args, data, payload, device),
        n_trials=min(args.trials_this_run, TARGET_COMPLETE - state_counts["COMPLETE"]),
        gc_after_trial=True, catch=(TrialRollover,),
    )
    print(json.dumps(counts(study), indent=2))


if __name__ == "__main__":
    main()

