#!/usr/bin/env python
"""Fit one arm of a matched PAGTN leave-one-task-out pair."""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import hashlib
import math
import os
from pathlib import Path
import time

PROCESS_STARTED = time.monotonic()

import certifi
import dgl
import torch
import wandb
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from torch.utils.data import DataLoader, Dataset

from protocol import PROTOCOL, TASKS, atomic_json, load_case, load_manifest, read_json, require, sha256


from status import pilot_case, require_pilot


MONITOR = "val_mae_avg"


def import_pinned(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_rows(path):
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            observed = tuple(int(float(row[task])) for task in TASKS)
            values = tuple(
                float(row[task + "_value"]) if present else 0.0
                for task, present in zip(TASKS, observed)
            )
            require(all(math.isfinite(value) for value in values), "Nonfinite source RI")
            rows.append((row["inchi"], row["smiles"], values, observed))
    return rows


def index_cache(cache, manifest, total_rows):
    header = read_json(cache / "manifest.json")
    require(header["source_sha256"] == manifest["dataset_sha256"], "Graph cache points to another matrix")
    require(tuple(header["task_order"]) == TASKS and header["rows"] == total_rows, "Graph cache layout differs")
    paths = {}
    for path in cache.rglob("*.pt"):
        require(path.stem.isdecimal(), f"Unexpected graph filename: {path.name}")
        row_id = int(path.stem)
        require(row_id not in paths, f"Duplicate graph ID: {row_id}")
        paths[row_id] = path
    require(set(paths) == set(range(total_rows)), "Graph cache row coverage differs")
    return paths


def load_graph(path, row_id, row):
    # Serialized DGL graphs are in the trusted, frozen experiment cache.
    item = torch.load(path, map_location="cpu", weights_only=False)
    require(int(item.get("row_id", -1)) == row_id, f"Graph row ID differs at {row_id}")
    require(str(item.get("InChI", item.get("inchi", ""))) == row[0], f"Graph InChI differs at {row_id}")
    require(str(item.get("smiles", "")).strip() == row[1].strip(), f"Graph SMILES differs at {row_id}")
    graph = item["graph"]
    require(graph.ndata["x"].shape[1] == 94 and graph.edata["edge_attr"].shape[1] == 42,
            f"Graph features differ at {row_id}")
    return graph


class MatchedDataset(Dataset):
    def __init__(self, rows, ids, graphs, hidden_task):
        self.rows = rows
        self.ids = ids
        self.graphs = graphs
        self.hidden_task = hidden_task

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        row_id = self.ids[index]
        _, _, labels, observed = self.rows[row_id]
        values = torch.tensor(labels, dtype=torch.float32)
        mask = torch.tensor(observed, dtype=torch.float32)
        if self.hidden_task is not None:
            values[self.hidden_task] = 0
            mask[self.hidden_task] = 0
        return self.graphs[row_id], values, mask, row_id


def collate(examples):
    graphs, values, masks, row_ids = zip(*examples)
    return dgl.batch(graphs), torch.stack(values), torch.stack(masks), {"row_id": list(row_ids)}


def make_loader(dataset, batch_size, generator, workers, *, shuffle=False):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
        generator=generator, num_workers=workers, persistent_workers=workers > 0,
    )


def instantiate(model_path, run, validation_counts):
    base = import_pinned(model_path, "matched_loto_frozen_pagtn")

    class CheckedPAGTN(base.PAGTNLightning):
        def on_validation_epoch_end(self):
            observed = self._val_count.detach().cpu().tolist()
            expected = [validation_counts[task] for task in TASKS]
            require(observed == expected, f"Validation mask differs: expected {expected}, got {observed}")
            super().on_validation_epoch_end()

    p = run["params"]
    return CheckedPAGTN(
        n_tasks=len(TASKS), task_weights=run["weights"], log_train_task_metrics=False,
        num_heads=4, hidden_features=p["hidden_features"], output_node_features=p["hidden_features"],
        num_layers=p["num_layers"], dropout=p["dropout"], learning_rate=p["learning_rate"],
        step_size=p["step_size"], gamma=p["gamma"],
    )


def parameter_digest(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class EpochEvidence(Callback):
    def __init__(self, path):
        self.path = path
        self.started = None

    def on_train_epoch_start(self, trainer, pl_module):
        self.started = time.monotonic()

    def on_validation_end(self, trainer, pl_module):
        score = float(trainer.callback_metrics[MONITOR])
        require(math.isfinite(score), "Nonfinite validation MAE")
        evidence = {
            "epoch": int(trainer.current_epoch) + 1,
            "epoch_seconds": time.monotonic() - self.started,
            "gpu_peak_bytes": torch.cuda.max_memory_allocated(),
            "validation_macro_mae": score,
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(evidence, allow_nan=False) + "\n")


def dump_predictions(path, batches, rows, ids, omitted, expected_counts):
    expected_ids = set(ids)
    seen = set()
    counts = dict.fromkeys(TASKS, 0)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_id", "inchi", "task", "y_true", "y_pred"))
        for batch in batches:
            predictions = batch["y_pred"].detach().cpu()
            masks = batch["mask"].detach().cpu()
            truth = batch["y_true"].detach().cpu()
            for position, raw_id in enumerate(batch["row_id"]):
                row_id = int(raw_id)
                require(row_id in expected_ids and row_id not in seen, f"Unexpected prediction row: {row_id}")
                seen.add(row_id)
                inchi, _, values, observed = rows[row_id]
                expected_mask = [flag if j != omitted else 0 for j, flag in enumerate(observed)]
                require(masks[position].tolist() == expected_mask, f"Prediction mask differs: {row_id}")
                for j, task in enumerate(TASKS):
                    if expected_mask[j]:
                        prediction = float(predictions[position, j])
                        require(math.isfinite(prediction), f"Nonfinite prediction: {row_id}/{task}")
                        require(float(truth[position, j]) == torch.tensor(values[j], dtype=torch.float32).item(),
                                f"Prediction label differs: {row_id}/{task}")
                        writer.writerow((row_id, inchi, task, values[j], prediction))
                        counts[task] += 1
    require(seen == expected_ids and counts == expected_counts, "Incomplete prediction coverage")
    os.replace(temporary, path)


def train(args):
    manifest_path = args.manifest.resolve()
    root = args.output_root.resolve()
    cache = args.graph_cache.resolve()
    manifest = load_manifest(manifest_path)
    manifest_hash = sha256(manifest_path)
    receipt = read_json(root / "CPU_PREFLIGHT_PASS.json")
    require(receipt.get("protocol") == PROTOCOL and receipt.get("status") == "PASS"
            and receipt.get("manifest_sha256") == manifest_hash
            and receipt.get("graph_cache") == str(cache)
            and receipt.get("cache_manifest_sha256") == sha256(cache / "manifest.json"),
            "CPU preflight did not validate these inputs")
    require(torch.cuda.is_available(), "A GPU allocation is required")
    require(args.num_workers >= 0 and args.rollover_seconds > 0, "Invalid worker/time settings")
    require(0 <= args.run_index < len(manifest["runs"]), "Run index is outside the manifest")
    run = manifest["runs"][args.run_index]
    case = manifest["cases"][run["case_index"]]
    split = load_case(manifest, case)
    smoke = args.stage == "smoke"
    if args.stage in ("smoke", "canary"):
        require(case == pilot_case(manifest) and run["seed"] == 72, "Pilot must use the planned case and seed")
    if args.stage in ("canary", "production"):
        require_pilot(manifest_path, manifest, root, cache, "smoke")
    if args.stage == "production":
        require_pilot(manifest_path, manifest, root, cache, "canary")
    namespace = root / "smoke" if smoke else root
    run_dir = namespace / "runs" / run["run_key"]
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    key = run["run_key"] + ("_SMOKE" if smoke else "")
    identity = {
        "protocol": PROTOCOL, "manifest_sha256": manifest_hash, "run_key": run["run_key"],
        "case_index": run["case_index"], "run_index": args.run_index, "omitted": run["omitted"],
        "fold": run["fold"], "arm": run["arm"], "seed": run["seed"],
        "selected_config_sha256": run["selected_config_sha256"], "split_sha256": case["split_sha256"],
        "smoke": smoke, "num_workers": args.num_workers,
    }
    identity_path = run_dir / "identity.json"
    if identity_path.exists():
        require(read_json(identity_path) == identity, "Run identity changed since the previous allocation")
    else:
        atomic_json(identity_path, identity)
    require(not (run_dir / "metrics.json").exists(), "Use the pair runner to verify and skip completed artifacts")

    rows = read_rows(manifest["dataset"])
    available = index_cache(cache, manifest, len(rows))
    names = ("train", "validation") if smoke else ("train", "validation", "test")
    graph_ids = set().union(*(set(split[part]) for part in names))
    graphs = {row_id: load_graph(available[row_id], row_id, rows[row_id]) for row_id in sorted(graph_ids)}
    omitted = TASKS.index(run["omitted"])
    training = run["training"]
    seed = run["seed"]
    seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("medium")
    model = instantiate(manifest["model_source"], run, case["counts"]["validation"])
    init_digest = parameter_digest(model)
    train_generator = torch.Generator().manual_seed(seed)
    validation_generator = torch.Generator().manual_seed(seed + 1000003)
    train_data = MatchedDataset(rows, split["train"], graphs, omitted if run["arm"] == "omission" else None)
    val_data = MatchedDataset(rows, split["validation"], graphs, omitted)
    train_loader = make_loader(train_data, training["batch_size"], train_generator, args.num_workers, shuffle=True)
    val_loader = make_loader(val_data, training["batch_size"], validation_generator, args.num_workers)
    rng = import_pinned(manifest["rng_source"], "matched_loto_frozen_rng")
    guard = rng.EpochTimeGuard(args.rollover_seconds)
    guard.started = PROCESS_STARTED
    checkpoint = ModelCheckpoint(dirpath=checkpoints, monitor=MONITOR, mode="min",
                                 save_top_k=1, save_last=True, save_weights_only=False,
                                 filename="best-{epoch:03d}-{step}")
    early_stop = EarlyStopping(monitor=MONITOR, mode="min", patience=training["patience"],
                               min_delta=training["min_delta"])
    started = time.monotonic()
    wandb_dir = namespace / "wandb"
    wandb_dir.mkdir(parents=True, exist_ok=True)
    os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
    os.environ["SSL_CERT_FILE"] = certifi.where()
    tracking = wandb.init(
        project="GCRI-Matched-LOTO-V1", group="disposable-smoke" if smoke else "matched-loto-pagtn",
        name=key, id=key, resume="allow", mode="online", dir=str(wandb_dir),
        settings=wandb.Settings(init_timeout=300),
        config={**identity, "params": run["params"], "task_weights": run["weights"],
                "training": training, "initial_parameter_sha256": init_digest,
                "outer_test_used_for_selection": False},
    )
    done = False
    try:
        require(tracking.settings.mode == "online" and bool(tracking.url), "W&B failed to start online")
        trainer = Trainer(
            accelerator="gpu", devices=1, max_epochs=1 if smoke else training["max_epochs"],
            min_epochs=1 if smoke else training["min_epochs"], num_sanity_val_steps=0,
            log_every_n_steps=250, enable_progress_bar=False, enable_model_summary=False,
            default_root_dir=str(run_dir), deterministic=False,
            callbacks=[checkpoint, early_stop, rng.EpochRNGState(train_generator, identity=identity),
                       guard, EpochEvidence(run_dir / "epoch_evidence.jsonl")],
            logger=[WandbLogger(experiment=tracking, log_model=False), CSVLogger(str(run_dir), name="history")],
        )
        torch.cuda.reset_peak_memory_stats()
        last = checkpoints / "last.ckpt"
        finished_path = run_dir / "TRAINING_FINISHED.json"
        if finished_path.exists():
            finished = read_json(finished_path)
        else:
            require(time.monotonic() - PROCESS_STARTED < args.rollover_seconds - 300,
                    "Insufficient allocation time after preparation")
            trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader,
                        ckpt_path=str(last) if last.exists() else None)
            epochs = int(trainer.current_epoch)
            complete = epochs >= (1 if smoke else training["max_epochs"]) or (
                not smoke and epochs >= training["min_epochs"] and early_stop.stopped_epoch > 0
            )
            if guard.triggered and not complete:
                require(last.is_file(), "Time guard stopped without a resume checkpoint")
                raise SystemExit(75)
            require(complete, "Training stopped before completing the specified protocol")
            require(checkpoint.best_model_path and checkpoint.best_model_score is not None, "Best checkpoint is missing")
            finished = {
                "epochs_completed": epochs,
                "optimizer_updates": int(trainer.global_step),
                "best_checkpoint": str(Path(checkpoint.best_model_path).resolve()),
                "validation_macro_mae": float(checkpoint.best_model_score),
                "early_stopped": early_stop.stopped_epoch > 0,
            }
            atomic_json(finished_path, finished)
        best = Path(finished["best_checkpoint"])
        require(best.parent == checkpoints and best.is_file() and last.is_file(), "Checkpoint identity is missing")
        part = "validation" if smoke else "test"
        prediction_data = MatchedDataset(rows, split[part], graphs, omitted)
        prediction_loader = make_loader(
            prediction_data, training["batch_size"],
            torch.Generator().manual_seed(seed + 2000003), args.num_workers
        )
        batches = trainer.predict(model, dataloaders=prediction_loader, ckpt_path=str(best))
        path = run_dir / "predictions.csv"
        dump_predictions(path, batches, rows, split[part], omitted, case["counts"][part])
        metrics = {
            **identity, **finished, "status": "SMOKE_COMPLETE" if smoke else "COMPLETE",
            "outer_test_evaluated": not smoke, "validation_counts": case["counts"]["validation"],
            "initial_parameter_sha256": init_digest, "wandb_mode": "online", "wandb_run_url": tracking.url,
            "predictions_sha256": sha256(path), "best_checkpoint_sha256": sha256(best),
            "resume_checkpoint": str(last.resolve()), "resume_checkpoint_sha256": sha256(last),
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "recorded_process_seconds": time.monotonic() - started,
        }
        atomic_json(run_dir / "metrics.json", metrics)
        done = True
    finally:
        tracking.finish(exit_code=0 if done else 1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "output-root", "graph-cache"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--run-index", type=int, required=True)
    parser.add_argument("--stage", choices=("smoke", "canary", "production"), required=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--rollover-seconds", type=int, default=25200)
    train(parser.parse_args())
