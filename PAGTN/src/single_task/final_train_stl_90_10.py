#!/usr/bin/env python
"""Train one final PAGTN-STL endpoint on the MTL-matched fixed 90/10 split."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import dgl
import pandas as pd
import torch
import wandb
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger
from torch.utils.data import DataLoader, Dataset

from single_task_model_8task import PAGTNSingleTaskLightning


TASK_ORDER = ("SP-KV", "NP-KV", "P-KV", "SP-VAN", "NP-VAN", "P-VAN", "MP-KV", "MP-VAN")
EXPECTED_COMPLETE_TRIALS = 34  # Historical controlled PAGTN studies.


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_payload(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class GraphRows(Dataset):
    def __init__(self, frame, cache_dir, row_ids, task):
        self.items = []
        value_col = f"{task}_value"
        for row_id in row_ids:
            row = frame.iloc[row_id]
            payload = load_payload(cache_dir / f"{row_id}.pt")
            if int(payload.get("row_id", row_id)) != row_id:
                raise ValueError(f"Graph-cache row mismatch at {row_id}")
            graph = payload["graph"]
            if graph.ndata["x"].shape[1] != 94 or graph.edata["edge_attr"].shape[1] != 42:
                raise ValueError(f"Incompatible PAGTN features at row {row_id}")
            self.items.append((graph, torch.tensor(float(row[value_col])), {
                "row_id": row_id,
                "inchi": str(row["inchi"]),
                "compound_name": str(row["compound_name"]),
                "smiles": str(row["smiles"]),
            }))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate(batch):
    graphs, labels, metadata = zip(*batch)
    keys = metadata[0].keys()
    return dgl.batch(graphs), torch.stack(labels), {key: [m[key] for m in metadata] for key in keys}


def loader(dataset, batch_size, workers, shuffle):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate,
                      num_workers=workers, pin_memory=False, persistent_workers=False)


def validate_inputs(args):
    csv_path, cache_dir = Path(args.csv), Path(args.featurized_dir)
    split_path, manifest_path = Path(args.split_cache), Path(args.optuna_manifest)
    for path in (csv_path, split_path, manifest_path, cache_dir / "manifest.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    frame = pd.read_csv(csv_path).reset_index(drop=True)
    split = json.loads(split_path.read_text(encoding="utf-8"))
    cache_manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    optuna = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_hash = sha256_file(csv_path)
    if split.get("split_type") != "final_90_10" or split.get("seed") != 72:
        raise ValueError("Expected the fixed seed-72 final 90/10 split")
    if split.get("dataset_sha256") != dataset_hash or cache_manifest.get("source_sha256") != dataset_hash:
        raise ValueError("CSV, split, and graph-cache provenance do not match")
    if split.get("task_order") != list(TASK_ORDER) or cache_manifest.get("task_order") != list(TASK_ORDER):
        raise ValueError("Task-order mismatch")
    required = {args.task, f"{args.task}_value", "inchi", "compound_name", "smiles"}
    if required - set(frame.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(frame.columns))}")
    selected = optuna.get("studies", {}).get(args.task)
    if optuna.get("task_order") != list(TASK_ORDER) or not selected:
        raise ValueError("Frozen STL Optuna manifest does not match this task")
    if selected.get("states", {}).get("COMPLETE") != EXPECTED_COMPLETE_TRIALS:
        raise ValueError("Historical PAGTN-STL study must contain exactly 34 COMPLETE trials")
    if selected.get("states", {}).get("RUNNING", 0) or selected.get("states", {}).get("WAITING", 0):
        raise ValueError("Frozen PAGTN-STL study still contains active trials")
    expected_params = {"num_layers", "hidden_features", "dropout", "learning_rate", "step_size", "gamma"}
    if set(selected["best_params"]) != expected_params:
        raise ValueError("Unexpected frozen hyperparameter schema")
    fold = split["folds"][0]
    train_all, val_all = set(map(int, fold["train_row_ids"])), set(map(int, fold["val_row_ids"]))
    mask = pd.to_numeric(frame[args.task], errors="raise").astype(int)
    values = pd.to_numeric(frame[f"{args.task}_value"], errors="coerce")
    if not mask.isin([0, 1]).all() or (mask.eq(1) & values.isna()).any():
        raise ValueError("Invalid task mask/target values")
    labeled = set(frame.index[mask.eq(1)].tolist())
    train_ids, val_ids = sorted(labeled & train_all), sorted(labeled & val_all)
    if len(train_ids) != fold["train_label_counts"][args.task] or len(val_ids) != fold["val_label_counts"][args.task]:
        raise ValueError("Endpoint subsets do not reproduce the MTL split label counts")
    return frame, selected, train_ids, val_ids, dataset_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASK_ORDER)
    parser.add_argument("--csv", default="data/multi_task_8RI_NIST_midpolar_no_external_duplicates.csv")
    parser.add_argument("--featurized-dir", default="data/featurized/multi_task_8RI_NIST_midpolar_no_external_duplicates")
    parser.add_argument("--split-cache", default="data/splits/mtl8_no_external_duplicates_90_10_seed72.json")
    parser.add_argument("--optuna-manifest", default="outputs/stl8_optuna_finalized_manifest.json")
    parser.add_argument("--output-root", default="outputs/final_stl8_90_10_no_external_duplicates")
    parser.add_argument("--checkpoint-root", default="checkpoints/final_stl8_90_10_no_external_duplicates")
    parser.add_argument("--local-log-root", default="outputs/final_stl8_90_10_no_external_duplicates_logs")
    parser.add_argument("--wandb-project", default="GCRI-PAGTN-STL-8Task-Final")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    if os.environ.get("WANDB_MODE", "online").lower() in {"offline", "disabled", "dryrun"} and not args.preflight_only:
        raise RuntimeError("Online W&B is required for final training")
    frame, selected, train_ids, val_ids, dataset_hash = validate_inputs(args)
    print(f"{args.task}: matched MTL split train={len(train_ids)}, validation={len(val_ids)}")
    print("Selected hyperparameters:", selected["best_params"])
    if args.preflight_only:
        print("PRE-FLIGHT PASSED")
        return

    output_dir, checkpoint_dir = Path(args.output_root) / args.task, Path(args.checkpoint_root) / args.task
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    completion_path = output_dir / "TRAINING_COMPLETE.json"
    if completion_path.is_file():
        print(f"Already complete; preserving {completion_path}")
        return
    train_data = GraphRows(frame, Path(args.featurized_dir), train_ids, args.task)
    val_data = GraphRows(frame, Path(args.featurized_dir), val_ids, args.task)
    params = selected["best_params"]
    seed_everything(72, workers=True)
    torch.set_float32_matmul_precision("medium")
    model = PAGTNSingleTaskLightning(**params, num_heads=4, output_node_features=params["hidden_features"])
    checkpoint = ModelCheckpoint(dirpath=checkpoint_dir, monitor="val_mae", mode="min", save_top_k=1,
        save_last=True, filename=f"final-{args.task}-90_10" + "-{epoch:03d}-{val_mae:.4f}")
    min_epochs = int(params["step_size"]) + 30
    run_id = f"pagtn-stl8-final-{args.task.lower()}-90-10-noext-connectivity-seed72-v1"
    try:
        run = wandb.init(project=args.wandb_project, name=f"PAGTN-STL8-final-{args.task}-90_10-no-external-seed72",
            id=run_id, resume="allow", group="PAGTN-STL8-final-external-validation", reinit=True,
            settings=wandb.Settings(init_timeout=300), config={
                "training_role": "final_model_for_external_prediction", "task": args.task,
                "seed": 72, "split": "MTL-matched fixed 90/10", "dataset_sha256": dataset_hash,
                "train_rows": len(train_ids), "validation_rows": len(val_ids),
                "selected_optuna_study": selected["study_name"], "selected_optuna_trial": selected["best_trial"],
                "selected_optuna_value": selected["best_value"], "selected_hyperparameters": params,
                "external_overlap_policy": "connectivity-level exclusion before featurization",
                "min_epochs": min_epochs, "max_epochs": args.max_epochs,
            })
    except Exception as exc:
        raise RuntimeError("Online W&B initialization failed; refusing untracked GPU training") from exc
    trainer = Trainer(accelerator="gpu", devices=1, min_epochs=min_epochs, max_epochs=args.max_epochs,
        logger=[WandbLogger(experiment=run, log_model=False), CSVLogger(save_dir=args.local_log_root, name=args.task)],
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="epoch"),
                   EarlyStopping(monitor="val_mae", mode="min", patience=30, min_delta=0.001)],
        log_every_n_steps=500, enable_progress_bar=False, enable_model_summary=False, deterministic=False,
        default_root_dir=str(output_dir))
    try:
        last = checkpoint_dir / "last.ckpt"
        trainer.fit(model, train_dataloaders=loader(train_data, args.batch_size, args.num_workers, True),
                    val_dataloaders=loader(val_data, args.batch_size, args.num_workers, False),
                    ckpt_path=str(last) if last.is_file() else None)
        if not checkpoint.best_model_path:
            raise RuntimeError("No best checkpoint was produced")
        metrics = trainer.validate(model, dataloaders=loader(val_data, args.batch_size, args.num_workers, False),
                                   ckpt_path=checkpoint.best_model_path, verbose=True)[0]
        payload = {"task": args.task, "dataset_sha256": dataset_hash, "split_cache": args.split_cache,
            "split_policy": "endpoint labels intersected with the exact MTL final 90/10 row partition",
            "train_rows": len(train_ids), "validation_rows": len(val_ids),
            "selected_optuna_study": selected["study_name"], "selected_optuna_trial": selected["best_trial"],
            "selected_hyperparameters": params, "best_checkpoint": checkpoint.best_model_path,
            "best_checkpoint_sha256": sha256_file(checkpoint.best_model_path),
            "validation_metrics": {k: float(v) for k, v in metrics.items()}}
        completion_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        run.log({f"best_checkpoint/{k}": float(v) for k, v in metrics.items()})
        run.summary["best_checkpoint_path"] = checkpoint.best_model_path
        print(f"Training complete: {completion_path}")
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
