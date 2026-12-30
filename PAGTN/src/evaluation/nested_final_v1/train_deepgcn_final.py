#!/usr/bin/env python
"""Train one selected nested-final DeepGCN--RT STL or MTL fold/seed."""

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
import pandas as pd
import torch
import torch.nn as nn
import wandb
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from protocol import (  # noqa: E402
    DATASET_SHA256, PRIMARY_SPLIT_SHA256, TASK_WEIGHTS, INTERNAL_TASK_ORDER, PROTOCOL_TAG, load_selected_config,
    run_key, sha256, split_expected_hash, atomic_json,
)
from runtime import validate_run, verify_or_write_identity, normalize_predictions, finalize_metrics, augment_config, normalize_all_outputs



ROLLOVER_EXIT = 75


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pagtn-root", type=Path, required=True)
    parser.add_argument("--deepgcn-src", type=Path, required=True)
    parser.add_argument("--run-config", type=Path, required=True)
    parser.add_argument("--scheme", choices=("primary", "morgan_cluster"), required=True)
    parser.add_argument("--mode", choices=("mtl", "stl"), required=True)
    parser.add_argument("--task", choices=INTERNAL_TASK_ORDER)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--seed", type=int, choices=(72, 172, 272), required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--mtl-cache-root", type=Path, required=True)
    parser.add_argument("--stl-cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--wandb-dir", type=Path, required=True)
    parser.add_argument("--wandb-project", default="GCRI-Nested10-Final-V1")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--min-epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--min-delta", type=float)
    parser.add_argument("--rollover-seconds", type=int, default=25200)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--run-suffix", default="")
    return parser.parse_args()


def atomic_save(payload: dict, destination: Path) -> None:
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def validate_split(args: argparse.Namespace, csv_path: Path, split_path: Path) -> dict:
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if args.mode == "mtl":
        if sha256(csv_path) != DATASET_SHA256 or split.get("dataset_sha256") != DATASET_SHA256:
            raise RuntimeError("MTL dataset/split hash mismatch")
        if sha256(split_path) != split_expected_hash(args.scheme):
            raise RuntimeError("MTL split hash differs from frozen protocol")
        if tuple(split.get("task_order", ())) != INTERNAL_TASK_ORDER:
            raise RuntimeError("MTL task order changed")
    else:
        if split.get("task") != args.task or split.get("single_task_csv_sha256") != sha256(csv_path):
            raise RuntimeError("STL dataset/split identity mismatch")
        if split.get("combined_csv_sha256") != DATASET_SHA256 or split.get("source_mtl_split_sha256") != PRIMARY_SPLIT_SHA256:
            raise RuntimeError("STL split derivation identity mismatch")
    if len(split.get("folds", [])) != 5:
        raise RuntimeError("Expected five folds")
    fold = split["folds"][args.fold]
    parts = [set(map(int, fold[name])) for name in (
        "inner_train_row_ids", "inner_val_row_ids", "outer_test_row_ids"
    )]
    if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
        raise RuntimeError("Nested partitions overlap")
    if set.union(*parts) != set(range(int(split["total_rows"]))):
        raise RuntimeError("Nested split does not cover every row")
    return split


def load_data(args: argparse.Namespace, mtl_paths, task_paths) -> dict:
    pagtn_root = args.pagtn_root.resolve()
    if args.mode == "mtl":
        item = mtl_paths(pagtn_root, args.mtl_cache_root.resolve())
    else:
        item = task_paths(pagtn_root, args.stl_cache_root.resolve(), args.task)
    manifest = json.loads(item["manifest"].read_text(encoding="utf-8"))
    if manifest.get("csv_sha256") != sha256(item["csv"]):
        raise RuntimeError("DeepGCN graph cache is stale relative to its CSV")
    split = validate_split(args, item["csv"], args.split.resolve())
    fold = split["folds"][args.fold]
    graphs, tensors = dgl.load_graphs(str(item["graphs"]))
    expected_rows = int(manifest["rows"])
    if len(graphs) != expected_rows or split["total_rows"] != expected_rows:
        raise RuntimeError("Graph, split, and manifest row counts differ")
    data = {
        "item": item, "manifest": manifest, "graphs": graphs,
        "train_ids": list(map(int, fold["inner_train_row_ids"])),
        "valid_ids": list(map(int, fold["inner_val_row_ids"])),
        "test_ids": list(map(int, fold["outer_test_row_ids"])),
        "frame": pd.read_csv(item["csv"]).reset_index(drop=True),
    }
    if args.mode == "mtl":
        data["labels"] = tensors["labels"].float()
        data["masks"] = tensors["masks"].float()
        expected = (expected_rows, len(INTERNAL_TASK_ORDER))
        if tuple(data["labels"].shape) != expected or tuple(data["masks"].shape) != expected:
            raise RuntimeError("MTL label/mask tensor shape mismatch")
    else:
        data["labels"] = tensors["labels"].float()
        if len(data["labels"]) != expected_rows:
            raise RuntimeError("STL label tensor length mismatch")
    return data


def build_loaders(args, data, IndexedMTLDataset, collate_mtl,
                  IndexedGraphDataset, collate_indexed, batch_size):
    generator = torch.Generator().manual_seed(args.seed)
    if args.mode == "mtl":
        make = lambda ids: IndexedMTLDataset(data["graphs"], data["labels"], data["masks"], ids)
        collate = collate_mtl
    else:
        make = lambda ids: IndexedGraphDataset(data["graphs"], data["labels"], ids)
        collate = collate_indexed
    train = DataLoader(make(data["train_ids"]), batch_size=batch_size, shuffle=True,
                       collate_fn=collate, num_workers=0, generator=generator)
    valid = DataLoader(make(data["valid_ids"]), batch_size=batch_size, shuffle=False,
                       collate_fn=collate, num_workers=0)
    test = DataLoader(make(data["test_ids"]), batch_size=batch_size, shuffle=False,
                      collate_fn=collate, num_workers=0)
    return train, valid, test, generator


def evaluate_stl(model, loader, device, loss_fn) -> dict:
    model.eval()
    loss_sum, count, records = 0.0, 0, []
    with torch.no_grad():
        for graph, target, row_ids in loader:
            graph, target = graph.to(device), target.to(device).reshape(-1, 1)
            prediction = model(graph)
            loss_sum += loss_fn(prediction, target).item() * len(target)
            count += len(target)
            records.append((row_ids.numpy(), target.cpu().numpy(), prediction.cpu().numpy()))
    truth = np.concatenate([item[1].reshape(-1) for item in records])
    pred = np.concatenate([item[2].reshape(-1) for item in records])
    return {"loss": loss_sum / count, "mae": float(np.mean(np.abs(truth - pred))), "records": records}


def prediction_frame(args, data: dict, evaluation: dict, include_missing=False) -> pd.DataFrame:
    rows = []
    if args.mode == "mtl":
        for row_ids, truth, prediction, mask in evaluation["records"]:
            for local_index, row_id in enumerate(row_ids):
                for task_index, task in enumerate(INTERNAL_TASK_ORDER):
                    if not include_missing and int(mask[local_index, task_index]) != 1:
                        continue
                    rows.append({
                        "protocol": PROTOCOL_TAG, "backbone": "deepgcn",
                        "scheme": args.scheme, "mode": args.mode, "task": task,
                        "fold": args.fold, "seed": args.seed, "row_id": int(row_id),
                        "inchi": str(data["frame"].iloc[int(row_id)]["inchi"]),
                        "observed": int(mask[local_index, task_index]), "mask": int(mask[local_index, task_index]),
                        "y_true": float(truth[local_index, task_index]) if int(mask[local_index, task_index]) == 1 else None,
                        "y_pred": float(prediction[local_index, task_index]),
                    })
    else:
        for row_ids, truth, prediction in evaluation["records"]:
            for local_index, row_id in enumerate(row_ids):
                rows.append({
                    "protocol": PROTOCOL_TAG, "backbone": "deepgcn",
                    "scheme": args.scheme, "mode": args.mode, "task": args.task,
                    "fold": args.fold, "seed": args.seed, "row_id": int(row_id),
                    "inchi": str(data["frame"].iloc[int(row_id)]["inchi"]),
                    "y_true": float(truth[local_index].reshape(-1)[0]),
                    "y_pred": float(prediction[local_index].reshape(-1)[0]),
                })
    frame = pd.DataFrame(rows)
    required = ["task", "fold", "seed", "inchi", "y_pred"] + ([] if include_missing else ["y_true"])
    if frame.empty or frame[required].isna().any().any():
        raise RuntimeError("DeepGCN prediction frame is empty or incomplete")
    return frame


def main() -> None:
    args = parse_args()
    if (args.mode == "stl") != (args.task is not None):
        raise ValueError("STL requires --task; MTL must not specify it")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.device != "cpu" and os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":16:8", ":4096:8"}:
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:16:8 before CUDA execution")
    deep_src = args.deepgcn_src.resolve()
    sys.path[:0] = [str(deep_src / "gcri"), str(deep_src / "gcri_mtl"), str(deep_src / "upstream"), str(deep_src)]
    from gcri_data import IndexedGraphDataset, collate_indexed, task_paths
    from gcri_mtl import (
        DeepGCNRTMTL, IndexedMTLDataset, collate_mtl,
        evaluate as evaluate_mtl, masked_weighted_smooth_l1,
        paths as mtl_paths, seed_everything,
    )
    from models import GCNModelWithEdgeAFPreadout

    config_path = args.run_config.resolve()
    config = load_selected_config(config_path)
    validate_run(config, args, "deepgcn")
    training, params = config["training"], config["deepgcn"]
    max_epochs = args.max_epochs or training["max_epochs"]
    min_epochs = args.min_epochs or training["min_epochs"]
    patience = args.patience or training["patience"]
    min_delta = args.min_delta if args.min_delta is not None else training["min_delta"]
    data = load_data(args, mtl_paths, task_paths)
    key = run_key("deepgcn", args.scheme, args.mode, args.fold, args.seed, args.task) + args.run_suffix
    target = args.task or "ALL"
    output_dir = args.output_root.resolve() / args.scheme / "deepgcn" / args.mode / target / f"fold_{args.fold}" / f"seed_{args.seed}"
    checkpoint_dir = args.checkpoint_root.resolve() / args.scheme / "deepgcn" / args.mode / target / f"fold_{args.fold}" / f"seed_{args.seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    verify_or_write_identity(output_dir, config, args, key)
    prediction_path, metrics_path = output_dir / ("smoke_validation_predictions.csv" if args.run_suffix else "outer_test_predictions.csv"), output_dir / "metrics.json"
    if prediction_path.is_file() and metrics_path.is_file():
        print(f"{key} already complete")
        return

    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    seed_everything(args.seed)
    train_loader, valid_loader, test_loader, generator = build_loaders(
        args, data, IndexedMTLDataset, collate_mtl,
        IndexedGraphDataset, collate_indexed, training["batch_size"],
    )
    if args.mode == "mtl":
        model = DeepGCNRTMTL(
            node_in_dim=data["manifest"]["node_dim"], edge_in_dim=data["manifest"]["edge_dim"],
            hidden_dim=params["hidden_dim"], num_layers=params["num_layers"],
            dropout=params["dropout"],
        ).to(device)
        weights = torch.tensor(TASK_WEIGHTS[config["task_weight_scheme"]], dtype=torch.float32, device=device)
        loss_fn = None
    else:
        model = GCNModelWithEdgeAFPreadout(
            node_in_dim=data["manifest"]["node_dim"], edge_in_dim=data["manifest"]["edge_dim"],
            hidden_feats=[params["hidden_dim"]] * params["num_layers"],
            output_norm="none", gru_out_layer=2, update_func="no_relu",
            dropout=params["dropout"], residual=True,
        ).to(device)
        weights = None
        loss_fn = nn.SmoothL1Loss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"], weight_decay=training["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=params["scheduler_T0"])
    best_path, last_path = checkpoint_dir / "best_model_weight.pth", checkpoint_dir / "last_state.pth"
    history_path = output_dir / "history.csv"
    start_epoch, best, best_epoch, stale, history, optimizer_updates = 0, float("inf"), -1, 0, [], 0
    if last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=False)
        if state["run_key"] != key or state["selected_config_sha256"] != sha256(config_path) or state["split_sha256"] != sha256(args.split.resolve()):
            raise RuntimeError("Resume checkpoint identity mismatch")
        model.load_state_dict(state["model_state"]); optimizer.load_state_dict(state["optimizer_state"]); scheduler.load_state_dict(state["scheduler_state"])
        start_epoch, best, best_epoch, stale, history = int(state["next_epoch"]), float(state["best"]), int(state["best_epoch"]), int(state["stale"]), list(state["history"])
        optimizer_updates = int(state.get("optimizer_updates", 0))
        random.setstate(state["python_random_state"]); np.random.set_state(state["numpy_random_state"]); torch.set_rng_state(state["torch_random_state"].cpu())
        if state["cuda_random_state"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda_random_state"]])
        generator.set_state(state["train_generator_state"].cpu())

    args.wandb_dir.resolve().mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        project=args.wandb_project, entity=args.wandb_entity, name=key, id=key,
        resume="allow", group=f"{PROTOCOL_TAG}-{args.scheme}-deepgcn-{args.mode}",
        job_type="selected-nested-final-refit", dir=str(args.wandb_dir.resolve()),
        reinit=True, settings=wandb.Settings(init_timeout=300),
        config={
            "protocol": PROTOCOL_TAG, "run_key": key, "candidate_id": config["candidate_id"],
            "scheme": args.scheme, "mode": args.mode, "task": args.task,
            "fold": args.fold, "seed": args.seed, "params": params,
            "task_weights": config["task_weight_scheme"] if args.mode == "mtl" else None,
            "selected_config_sha256": sha256(config_path),
            "dataset_sha256": sha256(data["item"]["csv"]),
            "split_sha256": sha256(args.split.resolve()),
            "outer_test_used_for_selection": False,
        },
    )
    if run.settings.mode != "online":
        run.finish(exit_code=1)
        raise RuntimeError("W&B did not initialize in online mode")
    (output_dir / "config.json").write_text(json.dumps({
        "protocol": PROTOCOL_TAG, "run_key": key, "candidate_id": config["candidate_id"],
        "scheme": args.scheme, "backbone": "deepgcn", "mode": args.mode,
        "task": args.task, "fold": args.fold, "seed": args.seed,
        "params": params, "training": training,
        "selected_config": str(config_path), "selected_config_sha256": sha256(config_path),
        "csv": str(data["item"]["csv"]), "csv_sha256": sha256(data["item"]["csv"]),
        "split": str(args.split.resolve()), "split_sha256": sha256(args.split.resolve()),
        "wandb_run_url": run.url,
    }, indent=2) + "\n", encoding="utf-8")

    augment_config(output_dir, config, args, key)
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    completed = False
    try:
        resume_finished = start_epoch >= max_epochs or (start_epoch >= min_epochs and stale >= patience)
        for epoch in range(max_epochs if resume_finished else start_epoch, max_epochs):
            epoch_started = time.monotonic()
            model.train(); loss_sum, seen = 0.0, 0
            for batch in train_loader:
                if args.mode == "mtl":
                    graph, target_values, mask, _ = batch
                    graph, target_values, mask = graph.to(device), target_values.to(device), mask.to(device)
                    prediction = model(graph)
                    loss = masked_weighted_smooth_l1(prediction, target_values, mask, weights)
                    size = len(target_values)
                else:
                    graph, target_values, _ = batch
                    graph, target_values = graph.to(device), target_values.to(device).reshape(-1, 1)
                    prediction = model(graph); loss = loss_fn(prediction, target_values); size = len(target_values)
                optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step(); optimizer_updates += 1
                loss_sum += loss.item() * size; seen += size
            scheduler.step()
            validation = evaluate_mtl(model, valid_loader, device, weights) if args.mode == "mtl" else evaluate_stl(model, valid_loader, device, loss_fn)
            value = validation["macro_mae"] if args.mode == "mtl" else validation["mae"]
            row = {"epoch": epoch, "learning_rate": optimizer.param_groups[0]["lr"], "train_loss": loss_sum / seen, "validation_mae": value, "seconds": time.monotonic() - epoch_started}
            history.append(row); print(json.dumps(row), flush=True); run.log(row, step=epoch)
            if value < best - min_delta:
                best, best_epoch, stale = value, epoch, 0; atomic_save(model.state_dict(), best_path)
            else:
                stale += 1
            state = {
                "format_version": 1, "run_key": key, "next_epoch": epoch + 1,
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "train_generator_state": generator.get_state(),
                "best": best, "best_epoch": best_epoch, "stale": stale, "history": history,
                "optimizer_updates": optimizer_updates,
                "python_random_state": random.getstate(), "numpy_random_state": np.random.get_state(),
                "torch_random_state": torch.get_rng_state(),
                "cuda_random_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "selected_config_sha256": sha256(config_path), "split_sha256": sha256(args.split.resolve()),
            }
            atomic_save(state, last_path); pd.DataFrame(history).to_csv(history_path, index=False)
            if epoch + 1 >= min_epochs and stale >= patience:
                completed = True; break
            if time.monotonic() - started + max(row["seconds"], 300.0) >= args.rollover_seconds:
                run.summary.update({"status": "ROLLOVER", "resume_next_epoch": epoch + 1})
                raise SystemExit(ROLLOVER_EXIT)
        else:
            completed = True
        if not completed or not best_path.is_file() or not last_path.is_file():
            raise RuntimeError("Training did not produce complete best/resumable checkpoints")
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        evaluation_loader = valid_loader if args.run_suffix else test_loader
        test_eval = evaluate_mtl(model, evaluation_loader, device, weights) if args.mode == "mtl" else evaluate_stl(model, evaluation_loader, device, loss_fn)
        frame = normalize_predictions(prediction_frame(args, data, test_eval), config, "inner_val" if args.run_suffix else "outer_test"); frame.to_csv(prediction_path, index=False)
        all_outputs_path = None
        if args.mode == "mtl" and not args.run_suffix:
            all_outputs = normalize_all_outputs(prediction_frame(args, data, test_eval, include_missing=True), config)
            all_outputs_path = output_dir / "outer_test_all_outputs.csv"
            all_outputs.to_csv(all_outputs_path, index=False)
        endpoint_mae = frame.assign(error=(frame.y_true - frame.y_pred).abs()).groupby("task").error.mean().to_dict()
        payload = {
            "protocol": PROTOCOL_TAG, "run_key": key, "candidate_id": config["candidate_id"],
            "scheme": args.scheme, "backbone": "deepgcn", "mode": args.mode,
            "task": args.task, "fold": args.fold, "seed": args.seed,
            "best_checkpoint": str(best_path.resolve()), "resume_checkpoint": str(last_path.resolve()),
            "best_inner_validation_mae": best, "best_epoch": best_epoch,
            "epochs_completed": len(history), "optimizer_updates": optimizer_updates,
            "trainable_parameters": int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)),
            "outer_test_endpoint_mae": endpoint_mae,
            "runtime_seconds": time.monotonic() - started,
            "max_gpu_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0,
            "selected_config_sha256": sha256(config_path), "split_sha256": sha256(args.split.resolve()),
            "outer_test_used_for_selection": False,
        }
        if all_outputs_path is not None:
            payload["all_outputs_prediction_file"] = str(all_outputs_path.resolve())
            payload["all_outputs_prediction_sha256"] = sha256(all_outputs_path)
        payload["prediction_file"] = str(prediction_path.resolve())
        payload = finalize_metrics(payload, config, args, key, run)
        atomic_json(metrics_path, payload)
        run.summary.update({"status": "COMPLETE", **payload})
    finally:
        run.finish()


if __name__ == "__main__":
    main()
