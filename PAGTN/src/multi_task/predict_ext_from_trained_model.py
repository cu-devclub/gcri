#!/usr/bin/env python

import os
import torch
import dgl
import numpy as np
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from model import PAGTNLightning

# ------------------------------------------------------------
# Tasks (MUST match training order)
# ------------------------------------------------------------
TASKS = ["NP-KV", "P-KV", "NP-VAN", "P-VAN"]

TASK_TO_VALUE_COL = {
    "NP-KV": "NP-KV_value",
    "P-KV": "P-KV_value",
    "NP-VAN": "NP-VAN_value",
    "P-VAN": "P-VAN_value",
}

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
# Collate function
# ------------------------------------------------------------
def collate_fn(batch):
    graphs = [b["graph"] for b in batch]
    return dgl.batch(graphs), batch


# ------------------------------------------------------------
# GLOBAL MAE (external data – no Lightning semantics)
# ------------------------------------------------------------
def compute_global_mae_from_df(df: pd.DataFrame, tasks):
    rows = []

    for t in tasks:
        m = df[f"mask_{t}"] == 1
        n_valid = int(m.sum())

        if n_valid == 0:
            mae = np.nan
        else:
            err = df.loc[m, f"pred_{t}"] - df.loc[m, f"true_{t}"]
            mae = float(np.mean(np.abs(err)))

        rows.append({
            "task": t,
            "MAE_Global": mae,
            "n_valid": n_valid,
        })

    return pd.DataFrame(rows)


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
    # 1) Dataset & DataLoader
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
    # 3) Inference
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
                    row[f"pred_{t}"] = float(val)
                all_rows.append(row)

    df_pred = pd.DataFrame(all_rows)

    # --------------------------------------------------------
    # 4) Merge with raw external CSV (deduplicate by SMILES)
    # --------------------------------------------------------
    df_raw = pd.read_csv(raw_csv_path)

    df_pred["smiles"] = df_pred["smiles"].astype(str).str.strip()
    df_raw["smiles"] = df_raw["smiles"].astype(str).str.strip()

    df_raw_unique = df_raw.drop_duplicates(subset=["smiles"])

    df_merged = df_pred.merge(
        df_raw_unique,
        on="smiles",
        how="left",
        suffixes=("", "_raw")
    )

    # --------------------------------------------------------
    # 5) Construct true_* and mask_* columns
    # --------------------------------------------------------
    for t, val_col in TASK_TO_VALUE_COL.items():
        true_col = f"true_{t}"
        mask_col = f"mask_{t}"

        if val_col not in df_merged.columns:
            print(f"⚠️ Warning: {val_col} missing → mask=0")
            df_merged[true_col] = np.nan
            df_merged[mask_col] = 0
            continue

        df_merged[true_col] = df_merged[val_col]
        df_merged[mask_col] = df_merged[val_col].notna().astype(int)

    # --------------------------------------------------------
    # 6) Reorder columns (analysis-friendly)
    # --------------------------------------------------------
    front_cols = [
        "row_id",
        "smiles",
        "group",
        "stratify_group",
    ]

    task_cols = []
    for t in TASKS:
        task_cols.extend([
            f"true_{t}",
            f"pred_{t}",
            f"mask_{t}",
        ])

    other_cols = [c for c in df_merged.columns if c not in front_cols + task_cols]
    df_merged = df_merged[front_cols + task_cols + other_cols]

    # --------------------------------------------------------
    # 7) Save predictions
    # --------------------------------------------------------
    df_merged.to_csv(out_csv, index=False)
    print(f"\n📁 Saved predictions to:\n   {out_csv}")

    # --------------------------------------------------------
    # 8) Compute GLOBAL MAE summary (external data)
    # --------------------------------------------------------
    df_mae = compute_global_mae_from_df(df_merged, TASKS)
    mae_out = "outputs/External_Global_MAE_from_CSV.csv"
    df_mae.to_csv(mae_out, index=False)

    print("\n====== EXTERNAL GLOBAL MAE (MASKED) ======")
    print(df_mae)
    print(f"\n📁 Saved external MAE summary to:\n   {mae_out}")

    # --------------------------------------------------------
    # 9) Final message
    # --------------------------------------------------------
    print("\n🎉 External inference complete.")
    print("Generated files:")
    print(f"  - {out_csv}")
    print(f"  - {mae_out}")
    print("\n⚠️ Note:")
    print("  External MAE is computed globally over valid samples.")
    print("  It is NOT Lightning-style batch-averaged MAE.")


if __name__ == "__main__":
    main()
