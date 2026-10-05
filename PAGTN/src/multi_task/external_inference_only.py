#!/usr/bin/env python3

import os
import sys
import argparse
import traceback

import torch
import dgl
import pandas as pd
from torch.utils.data import Dataset, DataLoader
from rdkit import Chem

from model import PAGTNLightning


# Must match model training/output order
TASKS = ["SP-KV", "NP-KV", "P-KV", "SP-VAN", "NP-VAN", "P-VAN"]


class InferencePTDataset(Dataset):
    """
    Loads .pt files for external prediction.

    Each .pt should contain:
      - graph
      - smiles
      - smiles_raw, optional
    """

    def __init__(self, pt_dir: str):
        self.records = []

        if not os.path.exists(pt_dir):
            raise RuntimeError(f"pt_dir does not exist: {pt_dir}")

        pt_files = sorted([f for f in os.listdir(pt_dir) if f.endswith(".pt")])

        print(f"[INFO] Found {len(pt_files)} .pt files in {pt_dir}", flush=True)

        for fname in pt_files:
            path = os.path.join(pt_dir, fname)
            data = torch.load(path, map_location="cpu")

            if not isinstance(data, dict) or "graph" not in data:
                print(f"[WARN] Skipping {fname}: missing graph", flush=True)
                continue

            self.records.append({
                "pt_name": fname,
                "pt_file_path": path,
                "graph": data["graph"],
                "smiles_pred": str(data.get("smiles", "")).strip(),
                "smiles_raw_pred": str(data.get("smiles_raw", "")).strip(),
            })

        if not self.records:
            raise RuntimeError("No valid .pt files with graph found.")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


def collate_fn(batch):
    graphs = [b["graph"] for b in batch]
    batched_graph = dgl.batch(graphs)
    return batched_graph, batch


def resolve_project_root() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.abspath(os.path.join(script_dir, "..", ".."))


def get_source_index_from_pt_name(pt_name):
    """
    Convert 123.pt -> 123.
    This assumes featurization saved files using original CSV row index.
    """
    base = os.path.splitext(str(pt_name))[0]

    try:
        return int(base)
    except ValueError:
        return None


def canonicalize_smiles(smiles):
    if pd.isna(smiles):
        return None

    smiles = str(smiles).strip()

    if smiles == "" or smiles.lower() == "nan":
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def run_prediction(dataset_name, ckpt_run_id, ckpt_name, batch_size):
    print("=== START 6-TASK EXTERNAL INFERENCE ===", flush=True)
    print("Python:", sys.executable, flush=True)
    print("CWD   :", os.getcwd(), flush=True)

    project_root = resolve_project_root()

    pt_dir = os.path.join(
        project_root,
        "data",
        "featurized",
        dataset_name,
    )

    in_csv = os.path.join(
        project_root,
        "data",
        f"{dataset_name}.csv",
    )

    ckpt_path = os.path.join(
        project_root,
        "wandb_log",
        "GCRI-PAGTN-MTL",
        ckpt_run_id,
        "checkpoints",
        ckpt_name,
    )

    out_dir = os.path.join(project_root, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    pred_only_csv = os.path.join(
        out_dir,
        f"{dataset_name}_6task_predictions_valid_pt_only.csv",
    )

    out_csv = os.path.join(
        out_dir,
        f"{dataset_name}_6task_predictions.csv",
    )

    out_csv_fixed = os.path.join(
        out_dir,
        f"{dataset_name}_6task_predictions_fixed_by_canonical_smiles.csv",
    )

    print("[INFO] dataset_name :", dataset_name, flush=True)
    print("[INFO] pt_dir       :", pt_dir, flush=True)
    print("[INFO] in_csv       :", in_csv, flush=True)
    print("[INFO] ckpt         :", ckpt_path, flush=True)
    print("[INFO] pred_only_csv:", pred_only_csv, flush=True)
    print("[INFO] out_csv      :", out_csv, flush=True)
    print("[INFO] out_csv_fixed:", out_csv_fixed, flush=True)
    print("[INFO] TASKS        :", TASKS, flush=True)

    if not os.path.exists(pt_dir):
        raise RuntimeError(f"pt_dir not found: {pt_dir}")

    if not os.path.exists(in_csv):
        raise RuntimeError(f"in_csv not found: {in_csv}")

    if not os.path.exists(ckpt_path):
        raise RuntimeError(f"ckpt not found: {ckpt_path}")

    dataset = InferencePTDataset(pt_dir)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    print(f"[INFO] Loading checkpoint: {ckpt_path}", flush=True)

    model = PAGTNLightning.load_from_checkpoint(
        ckpt_path,
        map_location="cpu",
    )

    model.eval()
    model.cpu()

    rows = []

    with torch.no_grad():
        for graphs, meta in loader:
            graphs = graphs.to("cpu")

            preds = model(graphs)

            if isinstance(preds, tuple):
                preds = preds[0]

            preds = preds.detach().cpu().numpy()

            if preds.ndim != 2:
                raise RuntimeError(
                    f"Expected prediction shape (B, n_tasks), got {preds.shape}"
                )

            if preds.shape[1] != len(TASKS):
                raise RuntimeError(
                    f"Model outputs {preds.shape[1]} tasks, but TASKS has {len(TASKS)}.\n"
                    f"Model output shape: {preds.shape}\n"
                    f"TASKS: {TASKS}"
                )

            for i, rec in enumerate(meta):
                pt_name = rec["pt_name"]

                row = {
                    "source_index": get_source_index_from_pt_name(pt_name),
                    "pt_name": pt_name,
                    "pt_file_path": rec["pt_file_path"],
                    "smiles_pred": rec["smiles_pred"],
                    "smiles_raw_pred": rec["smiles_raw_pred"],
                }

                for task_name, pred_value in zip(TASKS, preds[i]):
                    row[f"pred_{task_name}"] = float(pred_value)

                rows.append(row)

    df_pred = pd.DataFrame(rows)

    pred_cols = [f"pred_{task}" for task in TASKS]

    df_pred["canonical_smiles"] = df_pred["smiles_pred"].apply(canonicalize_smiles)

    df_pred.to_csv(pred_only_csv, index=False)
    print("[OK] Saved prediction-only CSV:", pred_only_csv, flush=True)

    # Load raw CSV
    try:
        df_raw = pd.read_csv(in_csv, encoding="utf-8")
    except UnicodeDecodeError:
        print("[WARN] UTF-8 failed for raw input CSV. Trying latin1 encoding...")
        df_raw = pd.read_csv(in_csv, encoding="latin1")

    if "smiles" not in df_raw.columns:
        raise RuntimeError("Input CSV must contain a 'smiles' column.")

    # Add original row index
    df_raw = df_raw.reset_index().rename(columns={"index": "source_index"})

    df_raw["canonical_smiles"] = df_raw["smiles"].apply(canonicalize_smiles)

    # Merge predictions by original row index
    df_pred_merge = df_pred[df_pred["source_index"].notna()].copy()
    df_pred_merge["source_index"] = df_pred_merge["source_index"].astype(int)

    merge_cols = [
        "source_index",
        "pt_name",
        "pt_file_path",
        "smiles_pred",
        "smiles_raw_pred",
        "canonical_smiles",
    ] + pred_cols

    df_out = df_raw.merge(
        df_pred_merge[merge_cols],
        on="source_index",
        how="left",
        suffixes=("", "_from_pt"),
    )

    df_out.to_csv(out_csv, index=False)
    print("[OK] Saved row-index merged CSV:", out_csv, flush=True)

    # Canonical-SMILES consistency fix:
    # same canonical SMILES should receive same averaged prediction
    pred_mean = (
        df_out.dropna(subset=["canonical_smiles"])
              .groupby("canonical_smiles", as_index=False)[pred_cols]
              .mean()
    )

    df_no_pred = df_out.drop(columns=pred_cols)

    df_fixed = df_no_pred.merge(
        pred_mean,
        on="canonical_smiles",
        how="left",
    )

    df_fixed.to_csv(out_csv_fixed, index=False)
    print("[OK] Saved canonical-SMILES fixed CSV:", out_csv_fixed, flush=True)

    # Checks
    first_pred_col = pred_cols[0]

    print(
        f"[INFO] Row-index prediction hits: "
        f"{df_out[first_pred_col].notna().sum()}/{len(df_out)}",
        flush=True,
    )

    print(
        f"[INFO] Fixed prediction hits: "
        f"{df_fixed[first_pred_col].notna().sum()}/{len(df_fixed)}",
        flush=True,
    )

    check_fixed = (
        df_fixed.dropna(subset=["canonical_smiles"])
                .groupby("canonical_smiles")[pred_cols]
                .nunique()
                .reset_index()
    )

    different_after_fix = check_fixed[(check_fixed[pred_cols] > 1).any(axis=1)]

    print(
        "[INFO] Same canonical SMILES with different predictions after fix:",
        len(different_after_fix),
        flush=True,
    )

    print("[INFO] Valid .pt files predicted:", len(df_pred), flush=True)
    print("[INFO] Input rows:", len(df_raw), flush=True)

    print("\nPreview fixed output:")
    print(df_fixed.head())

    print("=== DONE ===", flush=True)

def main():
    dataset_name = "Experimental_45_compounds" # eg. ExternalData_1, must match featurization dir and input CSV in data
    ckpt_run_id = "x0n9cjk4" 
    ckpt_name = "FINAL-PAGTN-best-no-folds.ckpt"
    batch_size = 32

    try:
        run_prediction(
            dataset_name=dataset_name,
            ckpt_run_id=ckpt_run_id,
            ckpt_name=ckpt_name,
            batch_size=batch_size,
        )

    except Exception:
        print("=== ERROR ===", flush=True)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()