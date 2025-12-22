#!/usr/bin/env python

import os
import torch
import dgl
import numpy as np
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from model import PAGTNLightning

TASKS = ["NP-KV", "P-KV", "NP-VAN", "P-VAN"]


# ------------------------------------------------------------
# Dataset for inference-only .pt files
# ------------------------------------------------------------
class InferencePTDataset(Dataset):
    def __init__(self, pt_dir):
        self.records = []

        for fname in sorted(os.listdir(pt_dir)):
            if not fname.endswith(".pt"):
                continue
            path = os.path.join(pt_dir, fname)
            data = torch.load(path, map_location="cpu")

            if not isinstance(data, dict) or "graph" not in data:
                print(f"⚠️ Skipping {fname}: no graph")
                continue

            self.records.append({
                "file_path": path,
                "graph": data["graph"],
                "smiles": data.get("smiles"),
                "row_id": data.get("row_id"),
            })

        if not self.records:
            raise RuntimeError("No valid .pt files found")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


# ------------------------------------------------------------
# Collate function (matches training logic)
# ------------------------------------------------------------
def collate_fn(batch):
    graphs = [b["graph"] for b in batch]
    return dgl.batch(graphs), batch


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():

    # =======================
    pt_dir = "data/featurized/ExternalDataUniqueSmiles"
    raw_csv_path = "data/ExternalDataUniqueSmiles.csv"
    ckpt_path = "wandb_log/GCRI-PAGTN-MTL/5kznnz6i/checkpoints/FINAL-PAGTN-best-no-folds.ckpt"
    out_csv = "outputs/ExternalData_Predictions_UniqueCompounds.csv"  
    batch_size = 32
    # =======================

    os.makedirs("outputs", exist_ok=True)

    # --------------------------------------------------------
    # 1) Load dataset + dataloader
    # --------------------------------------------------------
    dataset = InferencePTDataset(pt_dir)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    # --------------------------------------------------------
    # 2) Load model
    # --------------------------------------------------------
    print(f"\n📂 Loading checkpoint: {ckpt_path}")
    model = PAGTNLightning.load_from_checkpoint(
        ckpt_path, map_location="cpu"
    )
    model.eval()

    # --------------------------------------------------------
    # 3) Run inference
    # --------------------------------------------------------
    all_rows = []

    with torch.no_grad():
        for graphs, meta in loader:
            preds = model(graphs).cpu().numpy()

            for i, rec in enumerate(meta):
                row = {
                    "file_path": rec["file_path"],
                    "row_id": rec["row_id"],
                    "smiles": rec["smiles"],
                }
                for t, val in zip(TASKS, preds[i]):
                    row[f"pred_{t}"] = val
                all_rows.append(row)

    df_pred = pd.DataFrame(all_rows)

  
    # --------------------------------------------------------
    # 4) Merge with raw CSV (FIX: deduplicate)
    # --------------------------------------------------------
    df_raw = pd.read_csv(raw_csv_path)

    df_pred["smiles"] = df_pred["smiles"].astype(str).str.strip()
    df_raw["smiles"] = df_raw["smiles"].astype(str).str.strip()

    # KEEP ONE ROW PER SMILES (first occurrence)
    df_raw_unique = df_raw.drop_duplicates(subset=["smiles"])

    df_merged = df_pred.merge(
        df_raw_unique,
        on="smiles",
        how="left",
        suffixes=("", "_raw")
    )




    # --------------------------------------------------------
    # 5) Save
    # --------------------------------------------------------
    df_merged.to_csv(out_csv, index=False)
    print(f"\n📁 Saved predictions to:\n   {out_csv}")

    print("\n🎉 Inference complete.")


if __name__ == "__main__":
    main()

