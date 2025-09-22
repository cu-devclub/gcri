# splits.py
import os, json, math
import torch
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold

def list_featurized_records(featurized_dir):
    """Return a DataFrame with one row per .pt file and its stratify_group."""
    rows = []
    for root, _, files in os.walk(featurized_dir):
        for f in files:
            if f.endswith(".pt"):
                path = os.path.join(root, f)
                try:
                    d = torch.load(path, map_location="cpu")
                except Exception as e:
                    print(f"[skip] {path}: {e}")
                    continue
                if not all(k in d for k in ["graph", "labels", "masks", "smiles", "stratify_group"]):
                    print(f"[skip] {path}: missing required keys")
                    continue
                rows.append({"file_path": path, "stratify_group": d["stratify_group"]})
    if not rows:
        raise ValueError(f"No valid .pt found in {featurized_dir}")
    return pd.DataFrame(rows)

def build_or_load_splits(
    featurized_dir: str,
    cache_path: str,
    n_splits: int = 5,
    seed: int = 72,
    use_stratify: bool = True,
):
    """
    Returns a dict:
      {
        "meta": {...},
        "folds": [
            {"train_idx": [..], "val_idx": [..]},
            ...
        ]
      }
    Indices refer to rows in the DataFrame produced by list_featurized_records().
    """
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    df = list_featurized_records(featurized_dir)
    N = len(df)
    indices = np.arange(N)

    if use_stratify:
        # Stratify by 'stratify_group' (must be categorical/int-like)
        y = df["stratify_group"].values
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(skf.split(indices, y))
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(kf.split(indices))

    folds = []
    for tr, va in splits:
        folds.append({
            "train_idx": tr.tolist(),
            "val_idx":   va.tolist(),
        })

    payload = {
        "meta": {
            "featurized_dir": os.path.abspath(featurized_dir),
            "n_samples": N,
            "n_splits": n_splits,
            "seed": seed,
            "use_stratify": use_stratify,
        },
        "folds": folds
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload
