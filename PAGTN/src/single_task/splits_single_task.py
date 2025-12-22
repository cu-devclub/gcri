# splits_single_task.py
import os, json, torch, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold

def list_featurized_records(featurized_dir: str) -> pd.DataFrame:
    rows = []
    for root, _, files in os.walk(featurized_dir):
        for f in files:
            if not f.endswith(".pt"):
                continue
            path = os.path.join(root, f)
            try:
                d = torch.load(path, map_location="cpu")
            except Exception as e:
                print(f"[skip] {path}: {e}"); continue
            if "stratify_group" not in d:
                print(f"[skip] {path}: missing 'stratify_group'"); continue
            rows.append({"file_path": path, "stratify_group": d["stratify_group"]})
    if not rows:
        raise ValueError(f"No usable .pt files under {featurized_dir}")
    # Deterministic order across OS/filesystems
    rows.sort(key=lambda r: r["file_path"])
    return pd.DataFrame(rows)

def build_or_load_splits(
    featurized_dir: str,
    cache_path: str,
    n_splits: int = 5,
    seed: int = 72,
    use_stratify: bool = True,
):
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    df = list_featurized_records(featurized_dir)
    N = len(df)
    idx = np.arange(N)

    if use_stratify:
        y = df["stratify_group"].values
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        pairs = list(splitter.split(idx, y))
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        pairs = list(splitter.split(idx))

    folds = [{"train_idx": tr.tolist(), "val_idx": va.tolist()} for tr, va in pairs]

    payload = {
        "meta": {
            "featurized_dir": os.path.abspath(featurized_dir),
            "n_samples": N,
            "n_splits": n_splits,
            "seed": seed,
            "use_stratify": use_stratify,
        },
        "folds": folds,
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload
