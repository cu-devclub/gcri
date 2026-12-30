#!/usr/bin/env python
"""Predict eight RI endpoints for a provenance-checked external graph cache."""

import argparse
import hashlib
import json
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from model import PAGTNLightning


MODEL_TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)
DISPLAY_TASK_ORDER = (
    "NP-KV", "SP-KV", "MP-KV", "P-KV",
    "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ExternalGraphs(Dataset):
    def __init__(self, feature_dir: Path, rows: int):
        self.paths = [feature_dir / f"{idx}.pt" for idx in range(rows)]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        record = torch.load(self.paths[index], map_location="cpu")
        if int(record.get("row_id", -1)) != index:
            raise ValueError(f"row_id mismatch in {self.paths[index]}")
        return record["graph"], index, record.get("structure_id")


def collate(batch):
    graphs, row_ids, structure_ids = zip(*batch)
    return dgl.batch(graphs), list(row_ids), list(structure_ids)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/external_validation/experimental_compounds_unique_for_prediction.csv")
    parser.add_argument("--featurized-dir", default="data/featurized/external_validation_104_20260902")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/final_mtl8_90_10_no_external_duplicates/final-mtl8-90_10-epoch=151-val_mae_avg=24.1406.ckpt",
    )
    parser.add_argument("--output-dir", default="outputs/external_validation_104_20260902")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    feature_dir = Path(args.featurized_dir)
    checkpoint = Path(args.checkpoint)
    manifest_path = feature_dir / "manifest.json"
    for path in (csv_path, checkpoint, manifest_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    frame = pd.read_csv(csv_path).reset_index(drop=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_hash = sha256_file(csv_path)
    if manifest.get("source_sha256") != source_hash:
        raise ValueError("External CSV and graph-cache SHA-256 values do not match.")
    if manifest.get("rows") != len(frame):
        raise ValueError("External CSV and graph-cache row counts do not match.")
    if manifest.get("task_order") != list(MODEL_TASK_ORDER):
        raise ValueError("Feature manifest task order does not match model output order.")
    expected_paths = [feature_dir / f"{idx}.pt" for idx in range(len(frame))]
    if len(list(feature_dir.glob("*.pt"))) != len(frame) or not all(p.is_file() for p in expected_paths):
        raise ValueError("External graph cache is incomplete or contains extra .pt files.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    device = torch.device(args.device)
    model = PAGTNLightning.load_from_checkpoint(checkpoint, map_location=device)
    if int(model.n_tasks) != len(MODEL_TASK_ORDER):
        raise ValueError(f"Checkpoint outputs {model.n_tasks} tasks, expected 8.")
    model.to(device).eval()
    loader = DataLoader(
        ExternalGraphs(feature_dir, len(frame)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate,
    )

    predicted = np.empty((len(frame), len(MODEL_TASK_ORDER)), dtype=np.float32)
    seen = set()
    with torch.inference_mode():
        for graphs, row_ids, structure_ids in loader:
            graphs = graphs.to(device)
            values = model(graphs).detach().cpu().numpy()
            if values.shape != (len(row_ids), len(MODEL_TASK_ORDER)):
                raise ValueError(f"Unexpected prediction shape: {values.shape}")
            for offset, row_id in enumerate(row_ids):
                expected_structure = str(frame.iloc[row_id]["structure_id"])
                if str(structure_ids[offset]) != expected_structure:
                    raise ValueError(f"structure_id mismatch at row {row_id}")
                predicted[row_id] = values[offset]
                seen.add(row_id)
    if seen != set(range(len(frame))) or not np.isfinite(predicted).all():
        raise RuntimeError("Predictions are missing or contain non-finite values.")

    task_to_index = {task: idx for idx, task in enumerate(MODEL_TASK_ORDER)}
    wide = frame.copy()
    for task in DISPLAY_TASK_ORDER:
        wide[f"pred_{task}"] = predicted[:, task_to_index[task]]
    wide.insert(0, "prediction_row_id", range(len(wide)))

    id_columns = [
        "prediction_row_id", "structure_id", "smiles", "connectivity_smiles",
        "inchi", "inchikey", "compound_names", "source_datasets",
        "observation_ids", "observation_count", "review_required",
    ]
    id_columns = [column for column in id_columns if column in wide.columns]
    pred_columns = [f"pred_{task}" for task in DISPLAY_TASK_ORDER]
    other_columns = [column for column in wide.columns if column not in id_columns + pred_columns]
    wide = wide[id_columns + pred_columns + other_columns]

    long_rows = []
    for row_id, row in wide.iterrows():
        for task in DISPLAY_TASK_ORDER:
            long_rows.append({
                "prediction_row_id": row_id,
                "structure_id": row["structure_id"],
                "compound_names": row.get("compound_names"),
                "smiles": row["smiles"],
                "review_required": row.get("review_required"),
                "task": task,
                "predicted_RI": float(row[f"pred_{task}"]),
            })
    long = pd.DataFrame(long_rows)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    wide_csv = output_dir / "experimental_104_mtl8_predictions_wide.csv"
    long_csv = output_dir / "experimental_104_mtl8_predictions_long.csv"
    workbook = output_dir / "experimental_104_mtl8_predictions.xlsx"
    provenance_path = output_dir / "prediction_provenance.json"
    wide.to_csv(wide_csv, index=False)
    long.to_csv(long_csv, index=False)
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        wide.to_excel(writer, sheet_name="Predictions_Wide", index=False)
        long.to_excel(writer, sheet_name="Predictions_Long", index=False)
    provenance = {
        "schema_version": 1,
        "external_csv": str(csv_path),
        "external_csv_sha256": source_hash,
        "external_rows": len(frame),
        "feature_manifest": str(manifest_path),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "model_task_order": list(MODEL_TASK_ORDER),
        "display_task_order": list(DISPLAY_TASK_ORDER),
        "device": str(device),
        "review_required_rows": int(
            frame.get("review_required", pd.Series(False, index=frame.index))
            .astype(str).str.lower().eq("true").sum()
        ),
        "note": "Prediction-only output; no external error metrics were computed.",
    }
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Predicted {len(frame)} unique structures across 8 endpoints.")
    print(f"Wide CSV: {wide_csv}")
    print(f"Long CSV: {long_csv}")
    print(f"Excel: {workbook}")
    print(f"Provenance: {provenance_path}")


if __name__ == "__main__":
    main()
