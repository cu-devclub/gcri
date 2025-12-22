#!/usr/bin/env python
import os, json, argparse
import numpy as np, pandas as pd, torch, dgl
from tqdm import tqdm
from torch.nn.functional import normalize
from model import PAGTNLightning
from datamodule import PagtnDatasetSingleTask, PagtnDataModuleSingleTask
from splits_single_task import list_featurized_records

def normalize_name(x):
    name = os.path.basename(str(x))
    for p in ["NP-KV_", "P-KV_", "NP-VAN_", "P-VAN_"]: name = name.replace(p, "")
    return name.strip()

def evaluate_fold(ckpt, data_dir, split_cache, fold, task, batch_size=128):
    print(f"\n🔍 Evaluating {task} — fold {fold}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PAGTNLightning.load_from_checkpoint(ckpt).to(device).eval()

    with open(split_cache, "r") as f: split = json.load(f)
    val_idx = split["folds"][fold]["val_idx"]
    df = list_featurized_records(data_dir).iloc[val_idx].reset_index(drop=True)

    graphs, labels, groups = [], [], []
    for _, r in tqdm(df.iterrows(), total=len(df), desc="Loading graphs"):
        d = torch.load(r["file_path"], map_location="cpu")
        graphs.append(d["graph"]); labels.append(float(d["ri"]))
        groups.append(d.get("chemical_group", r.get("stratify_group", "Unknown")))

    dataset = PagtnDatasetSingleTask(graphs, np.array(labels, dtype=np.float32))
    dm = PagtnDataModuleSingleTask(csv_path=None)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                         collate_fn=dm._collate_fn, num_workers=8)

    y_true, y_pred, embs = [], [], []
    with torch.no_grad():
        for g, y in tqdm(loader, desc="Inference"):
            g, y = g.to(device), y.to(device)
            node_repr = model.pagtn.model(g, g.ndata["x"], g.edata["edge_attr"])
            g.ndata["h"] = node_repr
            graph_repr = normalize(dgl.mean_nodes(g, "h"), dim=1)
            embs.append(graph_repr.cpu())
            preds = model(g).flatten()
            y_true.extend(y.cpu().numpy()); y_pred.extend(preds.cpu().numpy())
    emb = torch.cat(embs).numpy()
    print("Embedding shape:", emb.shape)

    out_dir = os.path.join("outputs", "single_task_results", task, f"fold{fold}")
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "embeddings.npy"), emb)

    df_out = pd.DataFrame({
        "true_RI": y_true, "pred_RI": y_pred,
        "chemical_group": groups,
        "file_name": df["file_path"].apply(normalize_name)
    })
    df_out.to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    print(f"💾 Saved fold {fold} results → {out_dir}")
    return out_dir

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint"); p.add_argument("data_dir"); p.add_argument("split_cache")
    p.add_argument("--fold", type=int, default=None); p.add_argument("--task", type=str, default="NP-KV")
    p.add_argument("--batch_size", type=int, default=128)
    a = p.parse_args()
    if a.fold is None:
        for f in range(5): evaluate_fold(a.checkpoint, a.data_dir, a.split_cache, f, a.task, a.batch_size)
    else:
        evaluate_fold(a.checkpoint, a.data_dir, a.split_cache, a.fold, a.task, a.batch_size)
