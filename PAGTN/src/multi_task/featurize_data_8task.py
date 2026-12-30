#!/usr/bin/env python
"""Featurize the eight-task CSV into PAGTN graph tensors."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import torch
from dgllife.utils import PAGTNAtomFeaturizer, PAGTNEdgeFeaturizer, smiles_to_complete_graph
from rdkit import Chem


TASK_ORDER = (
    "SP-KV",
    "NP-KV",
    "P-KV",
    "SP-VAN",
    "NP-VAN",
    "P-VAN",
    "MP-KV",
    "MP-VAN",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataframe(df, csv_path):
    required = {"smiles", "stratify_group"}
    required.update(TASK_ORDER)
    required.update(f"{task}_value" for task in TASK_ORDER)
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")

    for task in TASK_ORDER:
        mask = pd.to_numeric(df[task], errors="raise")
        if not mask.isin([0, 1]).all():
            raise ValueError(f"{task} contains values other than 0 and 1")
        bad = mask.eq(1) & pd.to_numeric(df[f"{task}_value"], errors="coerce").isna()
        if bad.any():
            raise ValueError(f"{task} has {int(bad.sum())} masked-in missing targets")

    if df[list(TASK_ORDER)].sum(axis=1).eq(0).any():
        raise ValueError("Dataset contains rows with no active task label")


def featurize(csv_path, output_dir):
    csv_path = Path(csv_path)
    output_dir = Path(output_dir)
    manifest_path = output_dir / "manifest.json"
    output_dir.mkdir(parents=True, exist_ok=True)

    existing = list(output_dir.glob("*.pt"))
    if existing or manifest_path.exists():
        raise FileExistsError(
            f"{output_dir} already contains featurized data. Use a new directory "
            "to avoid mixing stale six-task and eight-task tensors."
        )

    df = pd.read_csv(csv_path).reset_index(drop=True)
    validate_dataframe(df, csv_path)

    atom_featurizer = PAGTNAtomFeaturizer(atom_data_field="x")
    edge_featurizer = PAGTNEdgeFeaturizer(bond_data_field="edge_attr", max_length=5)

    for idx, row in df.iterrows():
        smiles = str(row["smiles"]).strip()
        if Chem.MolFromSmiles(smiles) is None:
            raise ValueError(f"Invalid SMILES at row {idx}: {smiles}")

        graph = smiles_to_complete_graph(
            smiles,
            add_self_loop=True,
            node_featurizer=atom_featurizer,
            edge_featurizer=edge_featurizer,
        )
        labels = [
            float(row[f"{task}_value"]) if not pd.isna(row[f"{task}_value"]) else 0.0
            for task in TASK_ORDER
        ]
        masks = [float(row[task]) for task in TASK_ORDER]
        inchi = row.get("inchi", row.get("InChI"))

        torch.save(
            {
                "graph": graph,
                "labels": torch.tensor(labels, dtype=torch.float32),
                "masks": torch.tensor(masks, dtype=torch.float32),
                "row_id": int(idx),
                "smiles": smiles,
                "InChI": None if pd.isna(inchi) else str(inchi),
                "compound_name": None
                if pd.isna(row.get("compound_name"))
                else str(row.get("compound_name")),
                "stratify_group": str(row["stratify_group"]),
            },
            output_dir / f"{idx}.pt",
        )
        if (idx + 1) % 1000 == 0 or idx + 1 == len(df):
            print(f"Featurized {idx + 1:,}/{len(df):,}")

    manifest = {
        "source_csv": str(csv_path.resolve()),
        "source_sha256": sha256_file(csv_path),
        "rows": len(df),
        "task_order": list(TASK_ORDER),
        "task_label_counts": {task: int(df[task].sum()) for task in TASK_ORDER},
    }
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(f"Complete: {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="data/multi_task_8RI_NIST_midpolar_no_external_duplicates.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/featurized/multi_task_8RI_NIST_midpolar_no_external_duplicates",
    )
    args = parser.parse_args()
    featurize(args.csv, args.output_dir)


if __name__ == "__main__":
    main()
