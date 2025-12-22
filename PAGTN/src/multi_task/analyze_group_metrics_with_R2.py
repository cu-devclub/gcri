#!/usr/bin/env python

import pandas as pd
import numpy as np

# Path to your per-compound validation predictions
CSV_PATH = "outputs/Validation_ValSet_Predictions_withSmiles.csv"

# Must match column/task ordering in your model
TASKS = ["NP-KV", "P-KV", "NP-VAN", "P-VAN"]

def main():
    df = pd.read_csv(CSV_PATH)

    if "stratify_group_x" not in df.columns:
        raise ValueError("CSV must contain 'stratify_group' column.")

    rows = []

    for grp, gdf in df.groupby("stratify_group_x"):
        for t in TASKS:
            mask_col = f"mask_{t}"
            true_col = f"true_{t}"
            pred_col = f"pred_{t}"

            if mask_col not in gdf.columns:
                raise ValueError(f"Missing column {mask_col} in CSV.")

            # keep only rows where this task is valid
            m = gdf[mask_col] == 1
            sub = gdf[m]

            n_valid = len(sub)
            if n_valid == 0:
                rows.append({
                    "group": grp,
                    "task": t,
                    "n_valid": 0,
                    "MAE": np.nan,
                    "RMSE": np.nan,
                    "R2": np.nan,
                })
                continue

            y_true = sub[true_col].to_numpy(dtype=float)
            y_pred = sub[pred_col].to_numpy(dtype=float)

            # MAE & RMSE
            errors = y_pred - y_true
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(errors ** 2))

            # R^2 = 1 - SSE / SST
            ss_res = np.sum(errors ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

            if ss_tot == 0:
                r2 = np.nan  # undefined if all y_true are identical
            else:
                r2 = 1.0 - ss_res / ss_tot

            rows.append({
                "group": grp,
                "task": t,
                "n_valid": int(n_valid),
                "MAE": float(mae),
                "RMSE": float(rmse),
                "R2": float(r2),
            })

    result = pd.DataFrame(rows)

    # Save full table
    out_path = "outputs/Group_Metrics_with_R2.csv"
    result.to_csv(out_path, index=False)
    print(f"\n📁 Saved group metrics (MAE, RMSE, R2) to:\n   {out_path}")

    # Optional: show a quick summary for well-populated groups
    MIN_N = 20
    print(f"\n====== Groups with n_valid ≥ {MIN_N} (per task) sorted by MAE ======")
    for t in TASKS:
        sub = result[(result["task"] == t) & (result["n_valid"] >= MIN_N)]
        sub = sub.sort_values("MAE")
        print(f"\n--- {t} ---")
        print(sub[["group", "n_valid", "MAE", "R2"]].head(10))   # best 10
        print("\nWorst 10 by MAE:")
        print(sub[["group", "n_valid", "MAE", "R2"]].tail(10))

if __name__ == "__main__":
    main()
