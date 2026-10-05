#!/usr/bin/env python
"""One-at-a-time, resumable Optuna tuning for eight-output DeepGCN-RT-MTL."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch
import wandb
from torch.utils.data import DataLoader

from gcri_mtl import (
    TASK_ORDER, TASK_WEIGHT_OPTIONS, DeepGCNRTMTL, IndexedMTLDataset,
    collate_mtl, evaluate, load_cached_data, masked_weighted_smooth_l1,
    seed_everything, sha256,
)


BROAD_SEARCH_SPACE = {
    "num_layers": [3, 5, 8, 16],
    "hidden_dim": [64, 128, 200, 256],
    "dropout": [0.0, 0.1, 0.2, 0.3, 0.4],
    "learning_rate": {"low": 1e-4, "high": 3e-3, "log": True},
    "weight_decay": [0.0, 1e-6, 1e-5, 1e-4, 1e-3],
    "batch_size": [16, 32, 64],
    "task_weight_scheme": ["equal", "balanced"],
}
BROAD_REFERENCE = {
    "num_layers": 16, "hidden_dim": 200, "dropout": 0.1,
    "learning_rate": 0.001, "weight_decay": 0.0, "batch_size": 64,
    "task_weight_scheme": "balanced",
}

# Match the tunable training factors used by the historical PAGTN-MTL study.
# Depth and width remain model-specific because their numerical meanings are
# not interchangeable between PAGTN and DeepGCN-RT.
PAGTN_MATCHED_SEARCH_SPACE = {
    "num_layers": [3, 5, 8, 16],
    "hidden_dim": [64, 128, 200, 256],
    "dropout": [0.1, 0.2, 0.3],
    "learning_rate": [1e-4, 3e-4, 5e-4, 1e-3],
    "weight_decay": [0.0],
    "batch_size": [32],
    "task_weight_scheme": ["equal", "balanced"],
}
PAGTN_MATCHED_REFERENCE = {
    "num_layers": 16, "hidden_dim": 200, "dropout": 0.1,
    "learning_rate": 0.001, "weight_decay": 0.0, "batch_size": 32,
    "task_weight_scheme": "balanced",
}
SEARCH_SPACES = {
    "broad": BROAD_SEARCH_SPACE,
    "pagtn-matched": PAGTN_MATCHED_SEARCH_SPACE,
    "pagtn-matched-noprune": PAGTN_MATCHED_SEARCH_SPACE,
}
REFERENCES = {
    "broad": BROAD_REFERENCE,
    "pagtn-matched": PAGTN_MATCHED_REFERENCE,
    "pagtn-matched-noprune": PAGTN_MATCHED_REFERENCE,
}
# Backwards-compatible names used by historical helper scripts.
SEARCH_SPACE = BROAD_SEARCH_SPACE
REFERENCE = BROAD_REFERENCE


class TrialRollover(RuntimeError):
    """End one allocation cleanly while preserving the exact trial state."""


def counts(study):
    return {
        state.name: sum(t.state == state for t in study.trials)
        for state in optuna.trial.TrialState
    }


def make_loaders(data, batch_size, seed):
    train_generator = torch.Generator().manual_seed(seed)
    train = DataLoader(
        IndexedMTLDataset(data["graphs"], data["labels"], data["masks"], data["train_ids"]),
        batch_size=batch_size, shuffle=True, collate_fn=collate_mtl, num_workers=0,
        generator=train_generator,
    )
    valid = DataLoader(
        IndexedMTLDataset(data["graphs"], data["labels"], data["masks"], data["valid_ids"]),
        batch_size=batch_size, shuffle=False, collate_fn=collate_mtl, num_workers=0,
    )
    return train, valid, train_generator


def atomic_torch_save(payload, destination):
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def capture_resume_state(
    *, params, next_epoch, model, optimizer, scheduler, train_generator,
    best, best_epoch, stale, history, best_checkpoint, data,
):
    model_device = next(model.parameters()).device
    return {
        "format_version": 1,
        "params": params,
        "next_epoch": next_epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "train_generator_state": train_generator.get_state(),
        "best": best,
        "best_epoch": best_epoch,
        "stale": stale,
        "history": history,
        "best_checkpoint": str(best_checkpoint),
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "csv_sha256": data["manifest"]["csv_sha256"],
        "split_sha256": data["split_sha256"],
        "max_gpu_memory_allocated_bytes": (
            int(torch.cuda.max_memory_allocated(model_device))
            if model_device.type == "cuda" else 0
        ),
    }


def restore_random_state(state, train_generator):
    random.setstate(state["python_random_state"])
    np.random.set_state(state["numpy_random_state"])
    torch.set_rng_state(state["torch_random_state"].cpu())
    if state["cuda_random_state"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [generator_state.cpu() for generator_state in state["cuda_random_state"]]
        )
    train_generator.set_state(state["train_generator_state"].cpu())


def objective(trial, args, data, device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    search_space = args.search_space
    learning_rate_space = search_space["learning_rate"]
    params = {
        "num_layers": trial.suggest_categorical("num_layers", search_space["num_layers"]),
        "hidden_dim": trial.suggest_categorical("hidden_dim", search_space["hidden_dim"]),
        "dropout": trial.suggest_categorical("dropout", search_space["dropout"]),
        "learning_rate": (
            trial.suggest_categorical("learning_rate", learning_rate_space)
            if isinstance(learning_rate_space, list)
            else trial.suggest_float("learning_rate", **learning_rate_space)
        ),
        "weight_decay": trial.suggest_categorical("weight_decay", search_space["weight_decay"]),
        "batch_size": trial.suggest_categorical("batch_size", search_space["batch_size"]),
        "task_weight_scheme": trial.suggest_categorical(
            "task_weight_scheme", search_space["task_weight_scheme"]
        ),
    }
    seed_everything(args.seed)
    train_loader, valid_loader, train_generator = make_loaders(
        data, params["batch_size"], args.seed
    )
    model = DeepGCNRTMTL(
        node_in_dim=data["manifest"]["node_dim"], edge_in_dim=data["manifest"]["edge_dim"],
        hidden_dim=params["hidden_dim"], num_layers=params["num_layers"],
        dropout=params["dropout"],
    ).to(device)
    weights = torch.tensor(TASK_WEIGHT_OPTIONS[params["task_weight_scheme"]], device=device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=200)
    trial_dir = args.output_root.resolve() / f"trial_{trial.number}"
    trial_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = trial_dir / "best_model_weight.pth"
    resume_checkpoint = trial_dir / "last_state.pth"
    start_epoch, best, best_epoch, stale, history = 0, float("inf"), -1, 0, []
    resume_state = None
    resume_source = trial.user_attrs.get("resume_checkpoint")
    if resume_source:
        resume_source = Path(resume_source).resolve()
        if not resume_source.is_file():
            raise FileNotFoundError(f"Resume checkpoint is absent: {resume_source}")
        resume_state = torch.load(resume_source, map_location=device, weights_only=False)
        if resume_state.get("format_version") != 1 or resume_state["params"] != params:
            raise RuntimeError("Resume checkpoint format or hyperparameters do not match")
        if (resume_state["csv_sha256"] != data["manifest"]["csv_sha256"]
                or resume_state["split_sha256"] != data["split_sha256"]):
            raise RuntimeError("Resume checkpoint data identity does not match")
        model.load_state_dict(resume_state["model_state"])
        optimizer.load_state_dict(resume_state["optimizer_state"])
        scheduler.load_state_dict(resume_state["scheduler_state"])
        start_epoch = int(resume_state["next_epoch"])
        best = float(resume_state["best"])
        best_epoch = int(resume_state["best_epoch"])
        stale = int(resume_state["stale"])
        history = list(resume_state["history"])
        previous_best = Path(resume_state["best_checkpoint"])
        if previous_best.is_file():
            shutil.copy2(previous_best, checkpoint)

    run = wandb.init(
        project=args.wandb_project, entity=args.wandb_entity,
        name=f"{args.study_name}-trial{trial.number}",
        id=f"deepgcn-rt-mtl8-trial{trial.number}-{args.run_attempt}", resume="never",
        group=args.study_name, job_type="hyperparameter-tuning",
        dir=str(args.wandb_dir.resolve()), reinit=True,
        settings=wandb.Settings(init_timeout=300),
        tags=["DeepGCN-RT-MTL", "8-task", "tuning", args.run_attempt],
        config={
            **params, "task_order": TASK_ORDER,
            "task_weights": TASK_WEIGHT_OPTIONS[params["task_weight_scheme"]],
            "search_space": search_space, "protocol": args.protocol,
            "pruner": args.pruner_name, "seed": args.seed,
            "selection_metric": "validation_macro_mae",
            "csv_sha256": data["manifest"]["csv_sha256"],
            "split_sha256": data["split_sha256"],
            "retry_of_trial": trial.user_attrs.get("retry_of_trial"),
            "resume_checkpoint": str(resume_source) if resume_source else None,
            "start_epoch": start_epoch,
        },
    )
    if resume_state is not None:
        restore_random_state(resume_state, train_generator)
    objective_started = time.monotonic()
    try:
        for epoch in range(start_epoch, args.max_epochs):
            started = time.time()
            model.train()
            loss_sum, batches = 0.0, 0
            for graph, target, mask, _ in train_loader:
                graph, target, mask = graph.to(device), target.to(device), mask.to(device)
                loss = masked_weighted_smooth_l1(model(graph), target, mask, weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                loss_sum += loss.item()
                batches += 1
            scheduler.step()
            result = evaluate(model, valid_loader, device, weights)
            row = {
                "epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"],
                "train_loss": loss_sum / batches, "validation_loss": result["loss"],
                "validation_macro_mae": result["macro_mae"],
                "seconds": time.time() - started,
            }
            row.update({f"validation_mae/{task}": float(value)
                        for task, value in zip(TASK_ORDER, result["task_mae"])})
            history.append(row)
            print(json.dumps(row), flush=True)
            run.log(row, step=epoch)
            trial.report(result["macro_mae"], epoch)
            if result["macro_mae"] < best - args.min_delta:
                best, best_epoch, stale = result["macro_mae"], epoch, 0
                torch.save(model.state_dict(), checkpoint)
            else:
                stale += 1
            atomic_torch_save(
                capture_resume_state(
                    params=params, next_epoch=epoch + 1, model=model,
                    optimizer=optimizer, scheduler=scheduler,
                    train_generator=train_generator, best=best,
                    best_epoch=best_epoch, stale=stale, history=history,
                    best_checkpoint=checkpoint, data=data,
                ),
                resume_checkpoint,
            )
            trial.set_user_attr("resume_checkpoint", str(resume_checkpoint))
            trial.set_user_attr("resume_next_epoch", epoch + 1)
            if trial.should_prune():
                run.summary.update({
                    "segment_status": "pruned", "pruned_after_epoch": epoch,
                    "best_epoch_so_far": best_epoch,
                    "best_validation_macro_mae_so_far": best,
                })
                raise optuna.TrialPruned(
                    f"Pruned after epoch {epoch}; best macro MAE {best:.6f}"
                )
            if epoch + 1 >= args.min_epochs and stale >= args.patience:
                break
            elapsed = time.monotonic() - objective_started
            next_epoch_estimate = max(row["seconds"], 300.0)
            if (epoch + 1 < args.max_epochs
                    and elapsed + next_epoch_estimate >= args.rollover_seconds):
                trial.set_user_attr("rollover_reason", "allocation_wall_time_guard")
                trial.set_user_attr("rollover_after_epoch", epoch)
                run.summary.update({
                    "segment_status": "rolled_over",
                    "resume_next_epoch": epoch + 1,
                    "best_epoch_so_far": best_epoch,
                    "best_validation_macro_mae_so_far": best,
                })
                raise TrialRollover(
                    f"Saved epoch {epoch}; continue at epoch {epoch + 1} from "
                    f"{resume_checkpoint}"
                )

        pd.DataFrame(history).to_csv(trial_dir / "history.csv", index=False)
        config = {
            "model": "DeepGCN-RT-MTL", "trial": trial.number, "params": params,
            "protocol": args.protocol, "pruner": args.pruner_name,
            "retry_of_trial": trial.user_attrs.get("retry_of_trial"),
            "resumed_from_checkpoint": str(resume_source) if resume_source else None,
            "start_epoch": start_epoch,
            "task_order": list(TASK_ORDER),
            "task_weights": [float(value) for value in weights.cpu().numpy()],
            "seed": args.seed, "best_epoch": best_epoch,
            "best_validation_macro_mae": best,
            "csv_sha256": data["manifest"]["csv_sha256"],
            "split": str(data["split_path"]), "split_sha256": data["split_sha256"],
            "architecture_change": "original DeepGCN-RT scalar head widened to eight outputs",
            "loss": "masked weighted SmoothL1Loss",
            "selection_metric": "unweighted mean of eight validation task MAEs",
            "upstream_commit": Path("UPSTREAM_COMMIT").read_text().strip(),
        }
        config_path = trial_dir / "config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        trial.set_user_attr("best_epoch", best_epoch)
        trial.set_user_attr("best_checkpoint", str(checkpoint))
        trial.set_user_attr("trial_config", str(config_path))
        run.summary.update({"best_epoch": best_epoch, "best_validation_macro_mae": best})
        run.finish()
        return best
    except TrialRollover:
        run.finish(exit_code=0)
        raise
    except optuna.TrialPruned:
        run.finish(exit_code=0)
        raise
    except BaseException:
        run.finish(exit_code=1)
        raise


def write_status(study, args, data):
    state_counts = counts(study)
    args.output_root.mkdir(parents=True, exist_ok=True)
    csv_temp = args.output_root / f"trials.{os.getpid()}.tmp"
    study.trials_dataframe().to_csv(csv_temp, index=False)
    csv_temp.replace(args.output_root / "trials.csv")
    payload = {
        "study_name": args.study_name, "model": "DeepGCN-RT-MTL",
        "target_complete_trials": args.target_complete_trials,
        "trial_counts": state_counts, "protocol": args.protocol,
        "pruner": args.pruner_name,
        "search_space": args.search_space,
        "reference_enqueued": args.reference, "selection_metric": "validation_macro_mae",
        "csv_sha256": data["manifest"]["csv_sha256"],
        "split_sha256": data["split_sha256"],
    }
    if state_counts["COMPLETE"]:
        payload.update(best_trial=study.best_trial.number,
                       best_validation_macro_mae=study.best_value,
                       best_params=study.best_params)
    payload["ready_to_freeze"] = (
        state_counts["COMPLETE"] >= args.target_complete_trials
        and state_counts["RUNNING"] == 0 and state_counts["WAITING"] == 0
    )
    status_temp = args.output_root / f"study_status.{os.getpid()}.tmp"
    status_temp.write_text(json.dumps(payload, indent=2) + "\n")
    status_temp.replace(args.output_root / "study_status.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=tuple(SEARCH_SPACES), default="broad")
    parser.add_argument("--pagtn-root", type=Path, default=Path("../PAGTN"))
    parser.add_argument("--cache-root", type=Path, default=Path("data/processed/gcri_mtl_graphs"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/mtl/tuning"))
    parser.add_argument("--study-name", default="DeepGCN_RT_MTL8_CONTROLLED_V1")
    parser.add_argument("--storage", default="sqlite:///outputs/mtl/tuning/study.sqlite3")
    parser.add_argument("--target-complete-trials", type=int, default=30)
    parser.add_argument("--trials-this-run", type=int, default=1)
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--sampler-seed", type=int, default=72)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument(
        "--rollover-seconds", type=int, default=25200,
        help="Gracefully checkpoint and roll over before the outer SLURM timeout.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--wandb-project", default="GCRI-DeepGCN-RT-MTL-8Task")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-dir", type=Path, default=Path("wandb"))
    parser.add_argument("--run-attempt", default="v1")
    parser.add_argument("--allow-concurrent", action="store_true")
    args = parser.parse_args()
    if args.protocol == "pagtn-matched-noprune":
        if not (
            args.study_name.endswith("_NOPRUNE_V2")
            and "noprune_v2" in args.storage
            and "noprune_v2" in str(args.output_root)
            and "noprune" in args.wandb_project.lower()
        ):
            raise ValueError("No-pruning V2 requires isolated study, storage, output, and W&B project")
    args.search_space = SEARCH_SPACES[args.protocol]
    args.reference = REFERENCES[args.protocol]
    args.pruner_name = "MedianPruner" if args.protocol == "pagtn-matched" else "NopPruner"
    if args.target_complete_trials != 30:
        raise ValueError("Project policy requires 30 completed trials unless explicitly overridden")
    if args.rollover_seconds <= 0:
        raise ValueError("--rollover-seconds must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or
                          (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    data = load_cached_data(args.pagtn_root, args.cache_root, "tuning", 0)
    Path(args.storage.removeprefix("sqlite:///")).resolve().parent.mkdir(parents=True, exist_ok=True)
    storage = optuna.storages.RDBStorage(
        url=args.storage,
        engine_kwargs={"connect_args": {"timeout": 60}},
        heartbeat_interval=60,
        grace_period=600,
    )
    try:
        existing = optuna.load_study(study_name=args.study_name, storage=storage)
        existing_trials = len(existing.trials)
    except KeyError:
        existing_trials = 0
    sampler = optuna.samplers.TPESampler(
        seed=args.sampler_seed + existing_trials,
        n_startup_trials=20 if args.protocol in {"pagtn-matched", "pagtn-matched-noprune"} else 10,
        multivariate=True, n_ei_candidates=48,
    )
    pruner = (
        optuna.pruners.MedianPruner(
            n_startup_trials=5, n_warmup_steps=25, interval_steps=5
        )
        if args.protocol == "pagtn-matched"
        else optuna.pruners.NopPruner()
    )
    study = optuna.create_study(
        study_name=args.study_name, storage=storage, direction="minimize",
        sampler=sampler, pruner=pruner, load_if_exists=True,
    )
    state_counts = counts(study)
    if args.protocol == "pagtn-matched-noprune" and state_counts["PRUNED"]:
        raise RuntimeError(f"no-pruning V2 study contains PRUNED trials: {state_counts}")
    # A single WAITING trial is expected when the serial recovery helper has
    # enqueued an exact-parameter retry.  More than one active trial, or any
    # pre-existing RUNNING trial, indicates an unsafe concurrent/stale state.
    if (state_counts["RUNNING"] or state_counts["WAITING"] > 1) and not args.allow_concurrent:
        raise RuntimeError(f"Audit active trials before resuming: {state_counts}")
    if not any(
        t.state != optuna.trial.TrialState.FAIL
        and (t.params == args.reference or t.system_attrs.get("fixed_params") == args.reference)
        for t in study.trials
    ):
        study.enqueue_trial(args.reference)
    remaining = args.target_complete_trials - state_counts["COMPLETE"]
    if remaining > 0:
        study.optimize(lambda trial: objective(trial, args, data, device),
                       n_trials=min(remaining, args.trials_this_run), gc_after_trial=True,
                       catch=(TrialRollover,))
    final_counts = counts(study)
    if args.protocol == "pagtn-matched-noprune" and final_counts["PRUNED"]:
        raise RuntimeError(f"no-pruning V2 produced a PRUNED trial: {final_counts}")
    write_status(study, args, data)
    print((args.output_root / "study_status.json").read_text())


if __name__ == "__main__":
    main()
