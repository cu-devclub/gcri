#!/usr/bin/env python
"""Train the final eight-task PAGTN model on a fixed 90/10 train/validation split."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import torch
import wandb
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger

from datamodule import PagtnDataModuleMTL
from model import PAGTNLightning


TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)
EXPECTED_STUDY = "MT_HP_8TASK_CONTROLLED_V1"
EXPECTED_TRIAL = 19
EXPECTED_VALUE = 25.87502670288086
EXPECTED_PARAMS = {
    "num_layers": 3,
    "hidden_features": 1024,
    "dropout": 0.1,
    "learning_rate": 0.0003,
    "step_size": 70,
    "gamma": 0.3,
    "task_weight_scheme": "balanced",
}
EXPECTED_WEIGHTS = (8.9, 1.7, 3.0, 1.0, 2.3, 3.1, 20.3, 24.4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_global_seed(seed: int) -> None:
    seed_everything(seed, workers=True)
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_hyperparameters(best_path: Path):
    payload = read_json(best_path)
    if payload.get("study_name") != EXPECTED_STUDY:
        raise ValueError(f"Unexpected Optuna study: {payload.get('study_name')!r}")
    if payload.get("task_order") != list(TASK_ORDER):
        raise ValueError("Optuna task order does not match the eight-task model order.")
    if payload.get("best_params") != EXPECTED_PARAMS:
        raise ValueError(
            "The selected Optuna parameters changed; review rather than silently training."
        )
    if abs(float(payload.get("best_value")) - EXPECTED_VALUE) > 1e-10:
        raise ValueError("The selected Optuna objective value changed.")
    scheme = payload["best_params"]["task_weight_scheme"]
    weights = tuple(map(float, payload["task_weight_options"][scheme]))
    if weights != EXPECTED_WEIGHTS:
        raise ValueError("The selected balanced task weights changed.")
    return payload, dict(payload["best_params"]), weights


def validate_inputs(csv_path: Path, cache_dir: Path, split_path: Path, best_path: Path):
    for path in (csv_path, split_path, best_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not cache_dir.is_dir():
        raise FileNotFoundError(cache_dir)
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Featurization is incomplete: missing {manifest_path}. Wait for it to finish."
        )

    frame = pd.read_csv(csv_path).reset_index(drop=True)
    split = read_json(split_path)
    manifest = read_json(manifest_path)
    dataset_hash = sha256_file(csv_path)
    total_rows = len(frame)

    if split.get("split_type") != "final_90_10":
        raise ValueError("Expected a final_90_10 split cache.")
    if split.get("task_order") != list(TASK_ORDER):
        raise ValueError("Split task order mismatch.")
    if manifest.get("task_order") != list(TASK_ORDER):
        raise ValueError("Feature-cache task order mismatch.")
    if split.get("dataset_sha256") != dataset_hash:
        raise ValueError("Split JSON does not belong to the supplied CSV (SHA-256 mismatch).")
    if manifest.get("source_sha256") != dataset_hash:
        raise ValueError("Feature cache does not belong to the supplied CSV (SHA-256 mismatch).")
    if split.get("total_rows") != total_rows or manifest.get("rows") != total_rows:
        raise ValueError("CSV, split, and feature-cache row counts do not agree.")
    if split.get("seed") != 72 or abs(float(split.get("val_fraction")) - 0.10) > 1e-12:
        raise ValueError("Expected the predeclared 90/10 split with seed 72.")
    if len(split.get("folds", [])) != 1:
        raise ValueError("Final 90/10 split must contain exactly one fold entry.")

    fold = split["folds"][0]
    train_ids = set(map(int, fold["train_row_ids"]))
    val_ids = set(map(int, fold["val_row_ids"]))
    expected_ids = set(range(total_rows))
    if train_ids & val_ids or train_ids | val_ids != expected_ids:
        raise ValueError("Train/validation row IDs do not form a disjoint full partition.")

    actual_counts = {task: int(pd.to_numeric(frame[task], errors="raise").sum()) for task in TASK_ORDER}
    if split.get("total_label_counts") != actual_counts:
        raise ValueError("Split label counts do not match the CSV.")
    if manifest.get("task_label_counts") != actual_counts:
        raise ValueError("Feature manifest label counts do not match the CSV.")

    pt_paths = list(cache_dir.glob("*.pt"))
    numeric_stems = {int(path.stem) for path in pt_paths if path.stem.isdigit()}
    if len(pt_paths) != total_rows or numeric_stems != expected_ids:
        raise RuntimeError(
            f"Feature cache is incomplete or mixed: expected {total_rows:,} numbered .pt "
            f"files (0..{total_rows - 1}), found {len(pt_paths):,}."
        )

    optuna, params, weights = validate_hyperparameters(best_path)
    return frame, split, manifest, optuna, params, weights, dataset_hash


def metadata_values(batch_out, key, count):
    value = batch_out.get(key)
    if value is None:
        return [None] * count
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    elif isinstance(value, tuple):
        value = list(value)
    elif not isinstance(value, list):
        value = [value] * count
    if len(value) != count:
        raise ValueError(f"Metadata {key!r} has {len(value)} values; expected {count}.")
    return value


def save_validation_predictions(trainer, model, data_module, output_dir: Path):
    print("Predicting the fixed 10% validation set with loaded best weights...")
    batches = trainer.predict(
        model,
        dataloaders=data_module.val_dataloader(),
        ckpt_path=None,
        return_predictions=True,
    )
    rows = []
    for batch_out in batches:
        y_true = batch_out["y_true"].detach().cpu().numpy()
        y_pred = batch_out["y_pred"].detach().cpu().numpy()
        masks = batch_out["mask"].detach().cpu().numpy()
        count = y_true.shape[0]
        metadata = {
            key: metadata_values(batch_out, key, count)
            for key in (
                "row_id", "dataset_index", "pt_name", "smiles",
                "canonical_smiles", "InChI", "compound_name",
            )
        }
        for row_idx in range(count):
            for task_idx, task in enumerate(TASK_ORDER):
                rows.append({
                    "split": "final_90_10_val",
                    "row_id": metadata["row_id"][row_idx],
                    "dataset_index": metadata["dataset_index"][row_idx],
                    "pt_name": metadata["pt_name"][row_idx],
                    "InChI": metadata["InChI"][row_idx],
                    "compound_name": metadata["compound_name"][row_idx],
                    "smiles": metadata["smiles"][row_idx],
                    "canonical_smiles": metadata["canonical_smiles"][row_idx],
                    "task_index": task_idx,
                    "task": task,
                    "y_true": float(y_true[row_idx, task_idx]),
                    "y_pred": float(y_pred[row_idx, task_idx]),
                    "mask": int(masks[row_idx, task_idx]),
                })
    predictions = pd.DataFrame(rows)
    all_path = output_dir / "final_mtl8_90_10_val_predictions_all_tasks.csv"
    labeled_path = output_dir / "final_mtl8_90_10_val_predictions_labeled_only.csv"
    predictions.to_csv(all_path, index=False)
    predictions.loc[predictions["mask"] == 1].to_csv(labeled_path, index=False)
    print(f"Saved: {all_path} ({len(predictions):,} rows)")
    print(f"Saved: {labeled_path} ({int(predictions['mask'].sum()):,} rows)")
    return all_path, labeled_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/multi_task_8RI_NIST_midpolar_no_external_duplicates.csv")
    parser.add_argument("--featurized-dir", default="data/featurized/multi_task_8RI_NIST_midpolar_no_external_duplicates")
    parser.add_argument("--split-cache", default="data/splits/mtl8_no_external_duplicates_90_10_seed72.json")
    parser.add_argument("--best-json", default="outputs/optuna_multi_task_8task_controlled_v1_best.json")
    parser.add_argument("--output-dir", default="outputs/final_mtl8_90_10_no_external_duplicates")
    parser.add_argument("--checkpoint-dir", default="checkpoints/final_mtl8_90_10_no_external_duplicates")
    parser.add_argument("--local-log-dir", default="outputs/final_mtl8_90_10_no_external_duplicates_logs")
    parser.add_argument("--wandb-project", default="GCRI-PAGTN-MTL-8Task-Final")
    parser.add_argument("--seed", type=int, default=72)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--min-epochs", type=int, default=100)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate all immutable inputs and exit before W&B/GPU training.",
    )
    args = parser.parse_args()

    if args.seed != 72:
        raise ValueError("This controlled final split is fixed at seed 72.")
    if args.min_epochs < EXPECTED_PARAMS["step_size"] + 30:
        raise ValueError("min_epochs must make the first LR decay plus 30 epochs reachable (>=100).")
    if args.max_epochs < args.min_epochs:
        raise ValueError("max_epochs must be at least min_epochs.")
    if os.environ.get("WANDB_MODE", "online").lower() in {"offline", "disabled", "dryrun"}:
        raise RuntimeError("Online W&B is required; WANDB_MODE must not be offline/disabled.")

    csv_path = Path(args.csv)
    cache_dir = Path(args.featurized_dir)
    split_path = Path(args.split_cache)
    best_path = Path(args.best_json)
    output_dir = Path(args.output_dir)
    checkpoint_dir = Path(args.checkpoint_dir)

    frame, split, manifest, optuna, params, weights, dataset_hash = validate_inputs(
        csv_path, cache_dir, split_path, best_path
    )
    if args.preflight_only:
        print("PRE-FLIGHT PASSED")
        print(f"CSV/cache/split rows: {len(frame):,}")
        print("Dataset SHA-256:", dataset_hash)
        print("Optuna source:", f"{EXPECTED_STUDY} trial {EXPECTED_TRIAL}")
        print("Validation label counts:", split["folds"][0]["val_label_counts"])
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    completion_path = output_dir / "TRAINING_COMPLETE.json"
    if completion_path.exists():
        raise RuntimeError(f"A completed run already exists: {completion_path}")

    set_global_seed(args.seed)
    torch.set_float32_matmul_precision("medium")
    fold = split["folds"][0]
    print("========== FIXED EIGHT-TASK FINAL 90/10 CONFIGURATION ==========")
    print("dataset:", csv_path)
    print("dataset_rows:", len(frame))
    print("dataset_sha256:", dataset_hash)
    print("feature_manifest:", cache_dir / "manifest.json")
    print("split_cache:", split_path)
    print("train_rows:", len(fold["train_row_ids"]))
    print("validation_rows:", len(fold["val_row_ids"]))
    print("validation_label_counts:", fold["val_label_counts"])
    print("task_order:", TASK_ORDER)
    print("Optuna study:", optuna["study_name"])
    print("selected_trial:", EXPECTED_TRIAL)
    print("selected_value:", optuna["best_value"])
    print("selected_hyperparameters:", params)
    print("task_weights:", weights)
    print("epochs: min=", args.min_epochs, "max=", args.max_epochs)

    data_module = PagtnDataModuleMTL(
        csv_path=None,
        batch_size=args.batch_size,
        stratify=False,
        random_state=args.seed,
        num_workers=args.num_workers,
        featurizer_kwargs={"max_length": 5},
        use_featurized=True,
        featurized_dir=str(cache_dir),
        split_cache_path=str(split_path),
        fold_idx=0,
        include_metadata=True,
        task_order=TASK_ORDER,
    )
    model = PAGTNLightning(
        n_tasks=8,
        learning_rate=params["learning_rate"],
        dropout=params["dropout"],
        num_layers=params["num_layers"],
        num_heads=4,
        hidden_features=params["hidden_features"],
        output_node_features=params["hidden_features"],
        gamma=params["gamma"],
        step_size=params["step_size"],
        task_weights=weights,
        log_train_task_metrics=False,
    )

    checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        monitor="val_mae_avg",
        mode="min",
        save_top_k=1,
        save_last=True,
        save_weights_only=False,
        filename="final-mtl8-90_10-{epoch:03d}-{val_mae_avg:.4f}",
    )
    early_stop = EarlyStopping(
        monitor="val_mae_avg", mode="min", patience=30, min_delta=0.001
    )
    csv_logger = CSVLogger(save_dir=args.local_log_dir, name="seed72")
    run_id = "pagtn-mtl8-final-90-10-noext-connectivity-seed72-v1"
    try:
        run = wandb.init(
            project=args.wandb_project,
            name="PAGTN-MTL8-final-90_10-no-external-duplicates-seed72",
            id=run_id,
            resume="allow",
            group="PAGTN-MTL8-final-external-validation",
            reinit=True,
            settings=wandb.Settings(init_timeout=300),
            config={
                "training_role": "final_model_for_external_prediction",
                "split": "fixed stratified 90/10",
                "seed": args.seed,
                "task_order": TASK_ORDER,
                "task_weights": weights,
                "selected_optuna_trial": EXPECTED_TRIAL,
                "selected_optuna_value": optuna["best_value"],
                "selected_hyperparameters": params,
                "hyperparameter_source": f"{EXPECTED_STUDY} trial {EXPECTED_TRIAL}",
                "dataset_csv": str(csv_path),
                "dataset_rows": len(frame),
                "dataset_sha256": dataset_hash,
                "external_overlap_policy": "connectivity-level exclusion before featurization",
                "split_cache": str(split_path),
                "train_rows": len(fold["train_row_ids"]),
                "validation_rows": len(fold["val_row_ids"]),
                "train_label_counts": fold["train_label_counts"],
                "validation_label_counts": fold["val_label_counts"],
                "min_epochs": args.min_epochs,
                "max_epochs": args.max_epochs,
            },
        )
    except Exception as exc:
        raise RuntimeError(
            "Online W&B initialization failed; refusing to consume GPU time untracked."
        ) from exc

    wandb_logger = WandbLogger(experiment=run, log_model=False)
    trainer = Trainer(
        accelerator="gpu",
        devices=1,
        max_epochs=args.max_epochs,
        min_epochs=args.min_epochs,
        logger=[wandb_logger, csv_logger],
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="epoch"), early_stop],
        log_every_n_steps=500,
        enable_progress_bar=False,
        enable_model_summary=False,
        deterministic=False,
        default_root_dir=str(output_dir),
    )

    try:
        last_checkpoint = checkpoint_dir / "last.ckpt"
        resume_checkpoint = str(last_checkpoint) if last_checkpoint.is_file() else None
        print("Resuming:" if resume_checkpoint else "Starting fresh:", resume_checkpoint or "no last.ckpt")
        trainer.fit(model, datamodule=data_module, ckpt_path=resume_checkpoint)
        if not checkpoint.best_model_path or checkpoint.best_model_score is None:
            raise RuntimeError("Training completed without a best validation checkpoint.")

        print("\n========== BEST-CHECKPOINT 10% VALIDATION ==========")
        print("best_checkpoint:", checkpoint.best_model_path)
        print("best_recorded_val_mae_avg:", float(checkpoint.best_model_score.cpu()))
        validation_rows = trainer.validate(
            model,
            dataloaders=data_module.val_dataloader(),
            ckpt_path=checkpoint.best_model_path,
            verbose=True,
        )
        validation_metrics = {key: float(value) for key, value in validation_rows[0].items()}
        metrics_payload = {
            "task_order": list(TASK_ORDER),
            "dataset_sha256": dataset_hash,
            "dataset_rows": len(frame),
            "split_cache": str(split_path),
            "selected_optuna_trial": EXPECTED_TRIAL,
            "selected_hyperparameters": params,
            "task_weights": list(weights),
            "best_checkpoint": checkpoint.best_model_path,
            "best_recorded_val_mae_avg": float(checkpoint.best_model_score.cpu()),
            "validation_metrics": validation_metrics,
        }
        metrics_json = output_dir / "best_checkpoint_metrics.json"
        metrics_csv = output_dir / "best_checkpoint_metrics.csv"
        metrics_json.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
        pd.DataFrame([validation_metrics]).to_csv(metrics_csv, index=False)
        run.log({f"best_checkpoint/{key}": value for key, value in validation_metrics.items()})
        run.summary["best_checkpoint_path"] = checkpoint.best_model_path
        run.summary["best_checkpoint_val_mae_avg"] = validation_metrics["val_mae_avg"]
        all_predictions, labeled_predictions = save_validation_predictions(
            trainer, model, data_module, output_dir
        )
        completion = {
            **metrics_payload,
            "validation_predictions_all": str(all_predictions),
            "validation_predictions_labeled": str(labeled_predictions),
        }
        completion_path.write_text(json.dumps(completion, indent=2) + "\n", encoding="utf-8")
        print(f"Training complete: {completion_path}")
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
