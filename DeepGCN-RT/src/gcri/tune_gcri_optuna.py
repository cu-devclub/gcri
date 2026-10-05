#!/usr/bin/env python
"""Tune DeepGCN-RT on one immutable GCRI endpoint split.

The study is intentionally endpoint-specific and uses the same fixed 80/20
split used by the controlled PAGTN-STL tuning workflow.  One invocation runs
at most one trial so SLURM can give every trial its own wall-time allocation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

import dgl
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import wandb
from sklearn.metrics import mean_absolute_error
from torch.utils.data import DataLoader

from gcri_data import IndexedGraphDataset, TASKS, collate_indexed, sha256, task_paths
from models import GCNModelWithEdgeAFPreadout


DEPTHS = [3, 5, 8, 16]
HIDDEN_DIMS = [64, 128, 200, 256]
BROAD_DROPOUTS = [0.0, 0.1, 0.2, 0.3, 0.4]
BROAD_WEIGHT_DECAYS = [0.0, 1e-6, 1e-5, 1e-4, 1e-3]
MATCHED_DROPOUTS = [0.1, 0.2, 0.3]
MATCHED_LEARNING_RATES = [1e-4, 3e-4, 5e-4, 1e-3]
SMALL_TASKS = {"SP-KV", "MP-KV", "MP-VAN"}
PUBLISHED_REFERENCE = {
    "num_layers": 16,
    "hidden_dim": 200,
    "dropout": 0.1,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "batch_size": 64,
}
MATCHED_REFERENCE = {
    "num_layers": 16,
    "hidden_dim": 200,
    "dropout": 0.1,
    "learning_rate": 0.001,
    "weight_decay": 0.0,
    "batch_size": 32,
}


class TrialRollover(RuntimeError):
    """End an allocation cleanly after saving an exact continuation state."""


def atomic_torch_save(payload, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def batch_sizes(task: str) -> list[int]:
    # The paper used batch 8 for transfer datasets of 72--420 compounds.  We
    # retain batch 64 too so the published from-scratch setting is nested.
    return [8, 16, 32, 64] if task in SMALL_TASKS else [16, 32, 64]


def search_space(task: str, protocol: str = "broad") -> dict:
    if protocol in {"pagtn-matched", "pagtn-matched-noprune"}:
        return {
            "num_layers": DEPTHS,
            "hidden_dim": HIDDEN_DIMS,
            "dropout": MATCHED_DROPOUTS,
            "learning_rate": MATCHED_LEARNING_RATES,
            "weight_decay": [0.0],
            "batch_size": [32],
        }
    return {
        "num_layers": DEPTHS,
        "hidden_dim": HIDDEN_DIMS,
        "dropout": BROAD_DROPOUTS,
        "learning_rate": {"low": 1e-4, "high": 3e-3, "log": True},
        "weight_decay": BROAD_WEIGHT_DECAYS,
        "batch_size": batch_sizes(task),
    }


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


def evaluate(model, loader, device, loss_fn):
    model.eval()
    total_loss = 0.0
    labels, predictions = [], []
    with torch.no_grad():
        for graph, label, _ in loader:
            graph, label = graph.to(device), label.to(device).reshape(-1, 1)
            prediction = model(graph)
            total_loss += loss_fn(prediction, label).item() * len(label)
            labels.extend(label.cpu().numpy().reshape(-1).tolist())
            predictions.extend(prediction.cpu().numpy().reshape(-1).tolist())
    return (
        total_loss / len(labels),
        mean_absolute_error(np.asarray(labels), np.asarray(predictions)),
    )


def load_data(args):
    pagtn_root = args.pagtn_root.resolve()
    cache_root = args.cache_root.resolve()
    paths = task_paths(pagtn_root, cache_root, args.task)
    manifest = json.loads(paths["manifest"].read_text())
    split_path = (
        pagtn_root
        / "data"
        / "splits"
        / "single_tasks_8task_optuna"
        / f"{args.task}_optuna_80_20_seed72.json"
    )
    split = json.loads(split_path.read_text())
    csv_hash = sha256(paths["csv"])
    if manifest["csv_sha256"] != csv_hash:
        raise RuntimeError("Graph cache is stale relative to the endpoint CSV")
    if split["single_task_csv_sha256"] != csv_hash:
        raise RuntimeError("Optuna split is stale relative to the endpoint CSV")
    fold = split["folds"][0]
    train_ids = list(map(int, fold["train_row_ids"]))
    valid_ids = list(map(int, fold["val_row_ids"]))
    if set(train_ids) & set(valid_ids):
        raise RuntimeError("Tuning train and validation row IDs overlap")
    if sorted(train_ids + valid_ids) != list(range(manifest["rows"])):
        raise RuntimeError("Tuning split does not cover the endpoint exactly once")
    graphs, label_dict = dgl.load_graphs(str(paths["graphs"]))
    return {
        "graphs": graphs,
        "labels": label_dict["labels"].float(),
        "train_ids": train_ids,
        "valid_ids": valid_ids,
        "manifest": manifest,
        "csv_path": paths["csv"],
        "csv_sha256": csv_hash,
        "split_path": split_path,
        "split_sha256": sha256(split_path),
    }


def objective(trial, args, data, device):
    space = search_space(args.task, args.protocol)
    learning_rate_space = space["learning_rate"]
    params = {
        "num_layers": trial.suggest_categorical("num_layers", space["num_layers"]),
        "hidden_dim": trial.suggest_categorical("hidden_dim", space["hidden_dim"]),
        "dropout": trial.suggest_categorical("dropout", space["dropout"]),
        "learning_rate": (
            trial.suggest_categorical("learning_rate", learning_rate_space)
            if isinstance(learning_rate_space, list)
            else trial.suggest_float("learning_rate", **learning_rate_space)
        ),
        "weight_decay": trial.suggest_categorical("weight_decay", space["weight_decay"]),
        "batch_size": trial.suggest_categorical("batch_size", space["batch_size"]),
    }
    seed_everything(args.seed)
    train_generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        IndexedGraphDataset(data["graphs"], data["labels"], data["train_ids"]),
        batch_size=params["batch_size"], shuffle=True,
        collate_fn=collate_indexed, num_workers=0,
        generator=train_generator,
    )
    valid_loader = DataLoader(
        IndexedGraphDataset(data["graphs"], data["labels"], data["valid_ids"]),
        batch_size=params["batch_size"], shuffle=False,
        collate_fn=collate_indexed, num_workers=0,
    )
    model = GCNModelWithEdgeAFPreadout(
        node_in_dim=data["manifest"]["node_dim"],
        edge_in_dim=data["manifest"]["edge_dim"],
        hidden_feats=[params["hidden_dim"]] * params["num_layers"],
        output_norm="none", gru_out_layer=2, update_func="no_relu",
        dropout=params["dropout"], residual=True,
    ).to(device)
    loss_fn = nn.SmoothL1Loss(reduction="mean")
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params["learning_rate"],
        weight_decay=params["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=200
    )
    trial_dir = args.output_root.resolve() / args.task / f"trial_{trial.number}"
    trial_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = trial_dir / "best_model_weight.pth"
    resume_checkpoint = trial_dir / "last_state.pth"
    start_epoch, best_mae, best_epoch, stale_epochs, history = (
        0, float("inf"), -1, 0, []
    )
    resume_source = trial.user_attrs.get("resume_checkpoint")
    resume_state = None
    if resume_source:
        resume_source = Path(resume_source).resolve()
        state = torch.load(resume_source, map_location=device, weights_only=False)
        resume_state = state
        if state.get("params") != params:
            raise RuntimeError("Resume-state parameters do not match the retry trial")
        if (state.get("csv_sha256") != data["csv_sha256"]
                or state.get("split_sha256") != data["split_sha256"]):
            raise RuntimeError("Resume-state data identity does not match")
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        start_epoch = int(state["next_epoch"])
        best_mae = float(state["best_mae"])
        best_epoch = int(state["best_epoch"])
        stale_epochs = int(state["stale_epochs"])
        history = list(state["history"])
        previous_best = Path(state["best_checkpoint"])
        if previous_best.is_file():
            shutil.copy2(previous_best, checkpoint)
    args.wandb_dir.resolve().mkdir(parents=True, exist_ok=True)
    study_slug = "".join(
        char.lower() if char.isalnum() else "-" for char in args.study_name
    ).strip("-")
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=f"{args.study_name}-trial{trial.number}",
        id=f"{study_slug}-trial{trial.number}-{args.run_attempt}",
        resume="never",
        group=args.study_name,
        job_type="hyperparameter-tuning",
        dir=str(args.wandb_dir.resolve()),
        reinit=True,
        settings=wandb.Settings(init_timeout=300),
        tags=["DeepGCN-RT", args.task, "tuning"],
        config={
            "task": args.task,
            "trial": trial.number,
            "study_name": args.study_name,
            "parameters": params,
            "search_space": space,
            "protocol": args.protocol,
            "pruner": args.pruner_name,
            "seed": args.seed,
            "train_rows": len(data["train_ids"]),
            "validation_rows": len(data["valid_ids"]),
            "csv_sha256": data["csv_sha256"],
            "split_sha256": data["split_sha256"],
            "selection_metric": "validation_mae",
            "max_epochs": args.max_epochs,
            "min_epochs": args.min_epochs,
            "patience": args.patience,
            "resume_checkpoint": str(resume_source) if resume_source else None,
            "start_epoch": start_epoch,
        },
    )
    if resume_state is not None:
        random.setstate(resume_state["python_random_state"])
        np.random.set_state(resume_state["numpy_random_state"])
        torch.set_rng_state(resume_state["torch_random_state"].cpu())
        if resume_state["cuda_random_state"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(
                [value.cpu() for value in resume_state["cuda_random_state"]]
            )
        train_generator.set_state(resume_state["train_generator_state"].cpu())
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    objective_started = time.monotonic()
    for epoch in range(start_epoch, args.max_epochs):
        started = time.time()
        model.train()
        running_loss, seen = 0.0, 0
        for graph, label, _ in train_loader:
            graph, label = graph.to(device), label.to(device).reshape(-1, 1)
            prediction = model(graph)
            loss = loss_fn(prediction, label)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(label)
            seen += len(label)
        scheduler.step()
        valid_loss, valid_mae = evaluate(model, valid_loader, device, loss_fn)
        row = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train_loss": running_loss / seen,
            "validation_loss": valid_loss,
            "validation_mae": valid_mae,
            "seconds": time.time() - started,
        }
        history.append(row)
        print(json.dumps({"trial": trial.number, **params, **row}), flush=True)
        run.log(row, step=epoch)
        trial.report(valid_mae, epoch)
        if valid_mae < best_mae - args.min_delta:
            best_mae, best_epoch, stale_epochs = valid_mae, epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale_epochs += 1
        atomic_torch_save({
            "format_version": 1, "params": params, "next_epoch": epoch + 1,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "train_generator_state": train_generator.get_state(),
            "best_mae": best_mae, "best_epoch": best_epoch,
            "stale_epochs": stale_epochs, "history": history,
            "best_checkpoint": str(checkpoint),
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "cuda_random_state": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "csv_sha256": data["csv_sha256"],
            "split_sha256": data["split_sha256"],
            "max_gpu_memory_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device))
                if device.type == "cuda" else 0
            ),
        }, resume_checkpoint)
        trial.set_user_attr("resume_checkpoint", str(resume_checkpoint))
        trial.set_user_attr("resume_next_epoch", epoch + 1)
        if trial.should_prune():
            run.summary.update({
                "status": "pruned", "pruned_after_epoch": epoch,
                "best_validation_mae_so_far": best_mae,
            })
            run.finish(exit_code=0)
            raise optuna.TrialPruned(
                f"Pruned after epoch {epoch}; best MAE {best_mae:.6f}"
            )
        if epoch + 1 >= args.min_epochs and stale_epochs >= args.patience:
            break
        elapsed = time.monotonic() - objective_started
        if (epoch + 1 < args.max_epochs
                and elapsed + max(row["seconds"], 300.0) >= args.rollover_seconds):
            trial.set_user_attr("rollover_reason", "allocation_wall_time_guard")
            run.summary.update({
                "status": "rolled_over", "resume_next_epoch": epoch + 1,
                "best_validation_mae_so_far": best_mae,
            })
            run.finish(exit_code=0)
            raise TrialRollover(
                f"Continue at epoch {epoch + 1} from {resume_checkpoint}"
            )

    pd.DataFrame(history).to_csv(trial_dir / "history.csv", index=False)
    trial_config = {
        "task": args.task,
        "trial": trial.number,
        "protocol": args.protocol,
        "pruner": args.pruner_name,
        "params": params,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_validation_mae": best_mae,
        "train_rows": len(data["train_ids"]),
        "validation_rows": len(data["valid_ids"]),
        "csv": str(data["csv_path"]),
        "csv_sha256": data["csv_sha256"],
        "split": str(data["split_path"]),
        "split_sha256": data["split_sha256"],
        "upstream_commit": Path("UPSTREAM_COMMIT").read_text().strip(),
        "fixed_architecture": {
            "edge_features": True,
            "residual": True,
            "readout": "AttentiveFP-GRU",
            "gru_steps": 2,
            "output_norm": "none",
            "update_func": "no_relu",
        },
        "training": {
            "optimizer": "Adam",
            "loss": "SmoothL1Loss",
            "scheduler": "CosineAnnealingWarmRestarts(T_0=200)",
            "selection_metric": "validation_mae",
            "max_epochs": args.max_epochs,
            "min_epochs": args.min_epochs,
            "patience": args.patience,
            "min_delta": args.min_delta,
        },
        "max_gpu_memory_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda" else 0
        ),
    }
    (trial_dir / "config.json").write_text(json.dumps(trial_config, indent=2) + "\n")
    trial.set_user_attr("best_epoch", best_epoch)
    trial.set_user_attr("best_checkpoint", str(checkpoint))
    trial.set_user_attr("trial_config", str(trial_dir / "config.json"))
    run.summary.update(
        {
            "best_epoch": best_epoch,
            "best_validation_mae": best_mae,
            "best_checkpoint": str(checkpoint),
            "epochs_completed": len(history),
            "max_gpu_memory_allocated_bytes": trial_config[
                "max_gpu_memory_allocated_bytes"
            ],
        }
    )
    run.finish()
    return best_mae


def trial_counts(study) -> dict[str, int]:
    return {
        state.name: sum(t.state == state for t in study.trials)
        for state in optuna.trial.TrialState
    }


def write_status(study, args, data) -> None:
    counts = trial_counts(study)
    status_dir = args.output_root.resolve() / args.task
    status_dir.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(status_dir / "trials.csv", index=False)
    payload = {
        "study_name": args.study_name,
        "task": args.task,
        "storage": args.storage,
        "target_complete_trials": args.target_complete_trials,
        "trial_counts": counts,
        "protocol": args.protocol,
        "pruner": args.pruner_name,
        "search_space": search_space(args.task, args.protocol),
        "reference_enqueued": (
            MATCHED_REFERENCE if args.protocol in {"pagtn-matched", "pagtn-matched-noprune"} else PUBLISHED_REFERENCE
        ),
        "seed": args.seed,
        "csv": str(data["csv_path"]),
        "csv_sha256": data["csv_sha256"],
        "split": str(data["split_path"]),
        "split_sha256": data["split_sha256"],
    }
    if counts["COMPLETE"]:
        payload.update(
            best_trial=study.best_trial.number,
            best_validation_mae=study.best_value,
            best_params=study.best_params,
            best_checkpoint=study.best_trial.user_attrs.get("best_checkpoint"),
        )
    ready = (
        counts["COMPLETE"] >= args.target_complete_trials
        and counts["RUNNING"] == 0
        and counts["WAITING"] == 0
    )
    payload["ready_to_freeze"] = ready
    (status_dir / "study_status.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
    if ready:
        (status_dir / "selection_manifest.json").write_text(
            json.dumps(payload, indent=2) + "\n"
        )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=("broad", "pagtn-matched", "pagtn-matched-noprune"), default="broad")
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--pagtn-root", type=Path, default=Path("../PAGTN"))
    parser.add_argument(
        "--cache-root", type=Path, default=Path("data/processed/gcri_graphs")
    )
    parser.add_argument(
        "--output-root", type=Path, default=Path("outputs/tuning")
    )
    parser.add_argument("--study-name", required=True)
    parser.add_argument("--storage", required=True)
    parser.add_argument("--target-complete-trials", type=int, default=30)
    parser.add_argument("--trials-this-run", type=int, default=1)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--sampler-seed", type=int, default=72)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--rollover-seconds", type=int, default=25200)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--wandb-project", default="GCRI-DeepGCN-RT-8Task")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-dir", type=Path, default=Path("wandb"))
    parser.add_argument("--run-attempt", default="v1")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.pruner_name = "MedianPruner" if args.protocol == "pagtn-matched" else "NopPruner"
    if args.protocol == "pagtn-matched-noprune":
        if not (
            args.study_name.endswith("_NOPRUNE_V2")
            and "noprune_v2" in args.storage
            and "noprune_v2" in str(args.output_root)
            and "noprune" in args.wandb_project.lower()
        ):
            raise ValueError("No-pruning V2 requires isolated study, storage, output, and W&B project")
    if args.rollover_seconds <= 0:
        raise ValueError("--rollover-seconds must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested, but CUDA is unavailable")
    device = torch.device(
        "cuda"
        if args.device == "cuda"
        or (args.device == "auto" and torch.cuda.is_available())
        else "cpu"
    )
    data = load_data(args)
    Path(args.storage.removeprefix("sqlite:///")).resolve().parent.mkdir(
        parents=True, exist_ok=True
    )
    try:
        existing = optuna.load_study(
            study_name=args.study_name, storage=args.storage
        )
        existing_trials = len(existing.trials)
    except KeyError:
        existing_trials = 0
    sampler = optuna.samplers.TPESampler(
        seed=args.sampler_seed + existing_trials,
        n_startup_trials=20 if args.protocol in {"pagtn-matched", "pagtn-matched-noprune"} else 10,
        multivariate=True,
        n_ei_candidates=48,
    )
    pruner = (
        optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=25, interval_steps=5
        )
        if args.protocol == "pagtn-matched"
        else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )
    counts = trial_counts(study)
    if args.protocol == "pagtn-matched-noprune" and counts["PRUNED"]:
        raise RuntimeError(f"no-pruning V2 study contains PRUNED trials: {counts}")
    if counts["RUNNING"] or counts["WAITING"] > 1:
        raise RuntimeError(
            "Study contains RUNNING/WAITING trials; audit them before resuming: "
            f"{counts}"
        )
    reference = MATCHED_REFERENCE if args.protocol in {"pagtn-matched", "pagtn-matched-noprune"} else PUBLISHED_REFERENCE
    reference_present = any(
        trial.state != optuna.trial.TrialState.FAIL
        and (trial.params == reference or trial.system_attrs.get("fixed_params") == reference)
        for trial in study.trials
    )
    if not reference_present:
        study.enqueue_trial(reference)
    remaining = args.target_complete_trials - counts["COMPLETE"]
    if remaining > 0:
        study.optimize(
            lambda trial: objective(trial, args, data, device),
            n_trials=min(args.trials_this_run, remaining),
            gc_after_trial=True,
            catch=(TrialRollover,),
        )
    else:
        print(f"{args.task}: already has {counts['COMPLETE']} completed trials")
    final_counts = trial_counts(study)
    if args.protocol == "pagtn-matched-noprune" and final_counts["PRUNED"]:
        raise RuntimeError(f"no-pruning V2 produced a PRUNED trial: {final_counts}")
    write_status(study, args, data)
    print(json.dumps(json.loads(
        (args.output_root.resolve() / args.task / "study_status.json").read_text()
    ), indent=2))


if __name__ == "__main__":
    main()
