#!/usr/bin/env python
"""Predict 104 external structures with eight frozen final PAGTN-STL models."""

import argparse
import hashlib
import json
from pathlib import Path

import dgl
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from single_task_model_8task import PAGTNSingleTaskLightning


MODEL_TASK_ORDER = ("SP-KV", "NP-KV", "P-KV", "SP-VAN", "NP-VAN", "P-VAN", "MP-KV", "MP-VAN")
DISPLAY_TASK_ORDER = ("NP-KV", "SP-KV", "MP-KV", "P-KV", "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class ExternalGraphs(Dataset):
    def __init__(self, root, rows):
        self.root, self.rows = Path(root), rows
    def __len__(self): return self.rows
    def __getitem__(self, index):
        try: payload = torch.load(self.root / f"{index}.pt", map_location="cpu", weights_only=False)
        except TypeError: payload = torch.load(self.root / f"{index}.pt", map_location="cpu")
        return payload["graph"], index, str(payload.get("structure_id"))


def collate(batch):
    graphs, indices, ids = zip(*batch)
    return dgl.batch(graphs), list(indices), list(ids)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="data/external_validation/experimental_compounds_unique_for_prediction.csv")
    p.add_argument("--featurized-dir", default="data/featurized/external_validation_104_20260902")
    p.add_argument("--completion-root", default="outputs/final_stl8_90_10_no_external_duplicates")
    p.add_argument("--mtl-wide", default="outputs/external_validation_104_20260902/experimental_104_mtl8_predictions_wide.csv")
    p.add_argument("--output-dir", default="outputs/external_validation_104_pagtn_stl8_20260903")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=32)
    args = p.parse_args()
    csv_path, feature_dir = Path(args.csv), Path(args.featurized_dir)
    frame = pd.read_csv(csv_path).reset_index(drop=True)
    manifest = json.loads((feature_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("source_sha256") != sha256_file(csv_path) or manifest.get("rows") != len(frame):
        raise ValueError("External CSV/cache provenance mismatch")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    loader = DataLoader(ExternalGraphs(feature_dir, len(frame)), batch_size=args.batch_size,
                        shuffle=False, num_workers=0, collate_fn=collate)
    predicted, checkpoint_info = {}, {}
    for task in MODEL_TASK_ORDER:
        completion_path = Path(args.completion_root) / task / "TRAINING_COMPLETE.json"
        if not completion_path.is_file(): raise FileNotFoundError(completion_path)
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        checkpoint = Path(completion["best_checkpoint"])
        if sha256_file(checkpoint) != completion["best_checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash mismatch for {task}")
        model = PAGTNSingleTaskLightning.load_from_checkpoint(checkpoint, map_location=device).to(device).eval()
        values = np.empty(len(frame), dtype=np.float32)
        seen = set()
        with torch.inference_mode():
            for graphs, row_ids, structure_ids in loader:
                output = model(graphs.to(device)).detach().cpu().numpy()
                for offset, row_id in enumerate(row_ids):
                    if structure_ids[offset] != str(frame.iloc[row_id]["structure_id"]):
                        raise ValueError(f"Structure mismatch at row {row_id}")
                    values[row_id] = output[offset]; seen.add(row_id)
        if seen != set(range(len(frame))) or not np.isfinite(values).all():
            raise RuntimeError(f"Incomplete/nonfinite predictions for {task}")
        predicted[task] = values
        checkpoint_info[task] = {"path": str(checkpoint), "sha256": sha256_file(checkpoint)}
        del model
        if device.type == "cuda": torch.cuda.empty_cache()
    wide = frame.copy()
    for task in DISPLAY_TASK_ORDER: wide[f"pred_stl_{task}"] = predicted[task]
    mtl = pd.read_csv(args.mtl_wide)
    if mtl["structure_id"].tolist() != wide["structure_id"].tolist():
        raise ValueError("MTL and STL structure order differs")
    for task in DISPLAY_TASK_ORDER: wide[f"pred_mtl_{task}"] = mtl[f"pred_{task}"].to_numpy()
    id_cols = [c for c in ("structure_id", "compound_names", "smiles", "review_required") if c in wide]
    ordered = id_cols + [f"pred_mtl_{t}" for t in DISPLAY_TASK_ORDER] + [f"pred_stl_{t}" for t in DISPLAY_TASK_ORDER]
    combined = wide[ordered]
    long = combined.melt(id_vars=id_cols, var_name="model_endpoint", value_name="predicted_RI")
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    combined.to_csv(out / "experimental_104_pagtn_mtl_stl_predictions_wide.csv", index=False)
    long.to_csv(out / "experimental_104_pagtn_mtl_stl_predictions_long.csv", index=False)
    with pd.ExcelWriter(out / "experimental_104_pagtn_mtl_stl_predictions.xlsx", engine="openpyxl") as writer:
        combined.to_excel(writer, sheet_name="Predictions_Wide", index=False)
        long.to_excel(writer, sheet_name="Predictions_Long", index=False)
    provenance = {"schema_version": 1, "external_rows": len(frame), "external_csv": str(csv_path),
        "external_csv_sha256": sha256_file(csv_path), "display_task_order": list(DISPLAY_TASK_ORDER),
        "stl_checkpoints": checkpoint_info, "mtl_wide": str(args.mtl_wide),
        "mtl_wide_sha256": sha256_file(args.mtl_wide), "device": str(device),
        "note": "Prediction-only output; external metrics require measured RI values."}
    (out / "prediction_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Predicted {len(frame)} structures with all 8 PAGTN-STL models and merged GCRI-MTL results.")


if __name__ == "__main__": main()
