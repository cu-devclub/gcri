#!/usr/bin/env python

import os
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from pytorch_lightning import Trainer

from datamodule import PagtnDataModuleMTL
from model import PAGTNLightning

# Must match the task order in your model
TASKS = ["NP-KV", "P-KV", "NP-VAN", "P-VAN"]


def reconstruct_val_metadata(dm, seed: int = 72) -> pd.DataFrame:
    """
    Rebuild the SAME 90/10 split the datamodule used,
    and return the validation metadata DataFrame (val_df).

    Assumes datamodule internally used:
        test_size=0.1,
        random_state=seed,
        stratify=records['stratify_group'].
    """
    dm.setup("fit")

    # Built inside your datamodule
    records = dm._records_df.copy()

    train_df, val_df = train_test_split(
        records,
        test_size=0.1,
        random_state=seed,
        stratify=records["stratify_group"],
    )

    val_df = val_df.reset_index(drop=True)
    return val_df


def collect_val_preds_labels_masks_with_batches(model, dm, device: str = "cpu"):
    """
    Iterate over dm.val_dataloader() and collect:
      - predictions
      - labels
      - masks
      - batch indices (batch_idx) so we can mimic Lightning's per-batch MAE.
    """
    val_loader = dm.val_dataloader()

    preds_list = []
    labels_list = []
    masks_list = []
    batch_idx_list = []

    model.eval()
    model.to(device)

    print("🔍 Collecting validation predictions (batched like training)...")

    with torch.no_grad():
        for b_idx, batch in enumerate(val_loader):
            # datamodule._collate_fn → (batched_graph, labels, masks)
            graphs, labels, masks = batch

            graphs = graphs.to(device)
            labels = labels.to(device)
            masks = masks.to(device)

            outputs = model(graphs)  # shape: (B, n_tasks)

            preds_list.append(outputs.cpu())
            labels_list.append(labels.cpu())
            masks_list.append(masks.cpu())

            # record which batch each row came from
            batch_idx_list.extend([b_idx] * labels.size(0))

    preds = torch.cat(preds_list, dim=0).numpy()   # (N, n_tasks)
    labels = torch.cat(labels_list, dim=0).numpy() # (N, n_tasks)
    masks = torch.cat(masks_list, dim=0).numpy()   # (N, n_tasks)
    batch_idx = np.array(batch_idx_list, dtype=int)

    print(f"   ✔ Collected {preds.shape[0]} validation samples")
    return preds, labels, masks, batch_idx


def compute_lightning_style_mae_from_csv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recompute MAE in the same style Lightning uses:
      - compute MAE per batch (using masks)
      - then average those batch MAEs across all batches.

    Requires that df has:
      - 'batch_idx'
      - 'mask_<task>'
      - 'abs_error_<task>'
    """
    rows = []

    for t in TASKS:
        batch_maes = []

        for b_idx, chunk in df.groupby("batch_idx"):
            m = chunk[f"mask_{t}"] == 1
            if m.sum() == 0:
                continue  # no valid labels for this task in this batch

            mae_batch = chunk.loc[m, f"abs_error_{t}"].mean()
            batch_maes.append(mae_batch)

        if len(batch_maes) == 0:
            mae_epoch = float("nan")
        else:
            mae_epoch = float(np.mean(batch_maes))

        rows.append({
            "task": t,
            "MAE_LightningStyle_fromCSV": mae_epoch,
            "n_batches_used": len(batch_maes),
        })

    df_mae = pd.DataFrame(rows)
    return df_mae


def main():
    # ----- EDIT THESE PATHS IF NEEDED -----
    featurized_dir = "data/featurized/ALL-KVVAN-ISORAMP-G-C-P-TRAIN"
    ckpt_path = "wandb_log/GCRI-PAGTN-MTL/5kznnz6i/checkpoints/FINAL-PAGTN-best-no-folds.ckpt"
    raw_csv_path = "data/ALL-KVVAN-ISORAMP-G-C-P-TRAIN.csv"
    seed = 72
    # --------------------------------------

    os.makedirs("outputs", exist_ok=True)

    # 1) Build datamodule EXACTLY like training
    dm = PagtnDataModuleMTL(
        csv_path=None,
        batch_size=12,
        split_ratio=0.1,
        stratify=True,
        random_state=seed,
        num_workers=8,
        featurizer_kwargs={"max_length": 5},
        use_featurized=True,
        featurized_dir=featurized_dir,
        split_cache_path=None,
        fold_idx=None,
    )

    # 2) Load model checkpoint
    print(f"\n📂 Loading checkpoint from: {ckpt_path}")
    model = PAGTNLightning.load_from_checkpoint(ckpt_path, map_location="cpu")

    # 3) Let LIGHTNING recompute val metrics (this matches training)
    print("\n✅ Running Trainer.validate() to reproduce training metrics...")
    trainer = Trainer(
        accelerator="auto",
        devices="auto",
        logger=False,
        enable_checkpointing=False,
    )

    metrics_list = trainer.validate(model=model, datamodule=dm)
    metrics = metrics_list[0]  # dict

    df_metrics = pd.DataFrame(
        [{"metric": k, "value": float(v)} for k, v in metrics.items()]
    )
    metrics_out = os.path.join("outputs", "Validation_Metrics_from_Trainer.csv")
    df_metrics.to_csv(metrics_out, index=False)

    print("\n====== METRICS FROM TRAINER (SHOULD MATCH TRAINING) ======")
    print(df_metrics)
    print(f"\n📁 Saved metrics to: {metrics_out}")

    # 4) Rebuild validation metadata (same split & order as val_dataloader)
    val_meta = reconstruct_val_metadata(dm, seed=seed)

    # 5) Collect predictions, labels, masks, and batch_idx from val_dataloader
    preds, labels, masks, batch_idx = collect_val_preds_labels_masks_with_batches(
        model, dm, device="cpu"
    )

    # Sanity check: same length
    assert preds.shape[0] == val_meta.shape[0] == batch_idx.shape[0], \
        f"Mismatch: preds={preds.shape[0]}, val_meta={val_meta.shape[0]}, batch_idx={batch_idx.shape[0]}"

    # 6) Attach predictions & batch_idx to validation metadata table
    df_pred = val_meta.reset_index(drop=True).copy()
    df_pred["batch_idx"] = batch_idx

    for i, t in enumerate(TASKS):
        df_pred[f"true_{t}"] = labels[:, i]
        df_pred[f"pred_{t}"] = preds[:, i]
        df_pred[f"mask_{t}"] = masks[:, i]
        df_pred[f"abs_error_{t}"] = np.abs(labels[:, i] - preds[:, i])

    # 7) Extract row_id from file_path (e.g. .../10240.pt -> 10240)
    df_pred["row_id"] = df_pred["file_path"].apply(
        lambda p: int(os.path.splitext(os.path.basename(p))[0])
    )

    # 8) Load original training CSV to get SMILES + group + stratify_group
    df_raw = pd.read_csv(raw_csv_path)

    # If original file has no row_id, create it from index
    if "row_id" not in df_raw.columns:
        df_raw["row_id"] = df_raw.index

    # 9) Merge predictions with original metadata
    df_merged = df_pred.merge(df_raw, on="row_id", how="left")

    # 10) Move useful columns (SMILES / group) to the front
    front_cols = [
        "row_id",
        "smiles",          # from original CSV
        "group",           # from original CSV
        "stratify_group",  # from original CSV / records
        "file_path",
        "batch_idx",
    ]
    front_cols = [c for c in front_cols if c in df_merged.columns]
    other_cols = [c for c in df_merged.columns if c not in front_cols]
    df_merged = df_merged[front_cols + other_cols]

    merged_out = os.path.join(
        "outputs", "Validation_ValSet_Predictions_withSmiles.csv"
    )
    df_merged.to_csv(merged_out, index=False)

    print(f"\n📁 Saved merged prediction table (with SMILES & groups) to:\n   {merged_out}")

    # 11) Recompute Lightning-style MAE from the CSV using batch_idx
    df_for_mae = df_merged.copy()
    df_mae_csv = compute_lightning_style_mae_from_csv(df_for_mae)

    mae_out = os.path.join("outputs", "Validation_LightningStyle_MAE_from_CSV.csv")
    df_mae_csv.to_csv(mae_out, index=False)

    print("\n====== MAE RECONSTRUCTED FROM CSV (Lightning-style) ======")
    print(df_mae_csv)
    print(f"\n📁 Saved Lightning-style MAE-from-CSV to: {mae_out}")

    print("\n🎉 Done! You now have:")
    print("  - outputs/Validation_Metrics_from_Trainer.csv")
    print("  - outputs/Validation_ValSet_Predictions_withSmiles.csv")
    print("  - outputs/Validation_LightningStyle_MAE_from_CSV.csv")


if __name__ == "__main__":
    main()
