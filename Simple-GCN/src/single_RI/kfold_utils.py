import json, os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

def make_group_kfold_splits(df: pd.DataFrame, n_splits: int = 5, seed: int = 72, cache_path: str = None):
    """Create 5 folds grouped by SMILES to avoid data leakage across same compounds."""
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    rng = np.random.RandomState(seed)
    df = df.reset_index(drop=True).copy()
    smiles_col = next((c for c in df.columns if c.lower() == 'smiles'), None)
    if smiles_col is None:
        raise ValueError('No smiles column found!')

    groups = df[smiles_col].astype(str)

    gkf = GroupKFold(n_splits=n_splits)
    folds = []
    for tr_idx, va_idx in gkf.split(df, groups=groups):
        folds.append({'train_idx': tr_idx.tolist(), 'val_idx': va_idx.tolist()})

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(folds, f, indent=2)
    return folds