#!/usr/bin/env python
"""Featurize one endpoint-specific CSV with an auditable manifest."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem
from dgllife.utils import PAGTNAtomFeaturizer, PAGTNEdgeFeaturizer, smiles_to_complete_graph


TASK_ORDER = (
    "SP-KV", "NP-KV", "P-KV", "SP-VAN",
    "NP-VAN", "P-VAN", "MP-KV", "MP-VAN",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASK_ORDER)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=5)
    args = parser.parse_args()

    csv_path = Path(args.csv).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_graphs = sorted(output_dir.glob("*.pt"))
    if existing_graphs:
        raise FileExistsError(
            f"Refusing to mix with {len(existing_graphs)} existing .pt files in {output_dir}."
        )

    frame = pd.read_csv(csv_path).reset_index(drop=True)
    required = {"inchi", "compound_name", "smiles", "ri", "group", "stratify_group"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Input CSV is missing columns: {missing}")
    if frame.empty or frame[list(required)].isna().any().any():
        raise ValueError("Input CSV is empty or contains missing required values.")
    if frame["inchi"].duplicated().any():
        raise ValueError("Input CSV contains duplicate InChIs.")

    atom_featurizer = PAGTNAtomFeaturizer(atom_data_field="x")
    edge_featurizer = PAGTNEdgeFeaturizer(
        bond_data_field="edge_attr", max_length=args.max_length
    )
    for row_id, row in frame.iterrows():
        smiles = str(row["smiles"]).strip()
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError(f"Invalid SMILES at row {row_id}: {smiles}")
        canonical_smiles = Chem.MolToSmiles(molecule, canonical=True)
        graph = smiles_to_complete_graph(
            canonical_smiles,
            add_self_loop=True,
            node_featurizer=atom_featurizer,
            edge_featurizer=edge_featurizer,
        )
        torch.save(
            {
                "graph": graph,
                "ri": float(row["ri"]),
                "row_id": int(row_id),
                "task": args.task,
                "inchi": str(row["inchi"]),
                "compound_name": str(row["compound_name"]),
                "smiles": smiles,
                "canonical_smiles": canonical_smiles,
                "group": str(row["group"]),
                "stratify_group": str(row["stratify_group"]),
            },
            output_dir / f"{row_id}.pt",
        )

    graph_files = sorted(output_dir.glob("*.pt"))
    if len(graph_files) != len(frame):
        raise RuntimeError(
            f"Saved {len(graph_files)} graph files for {len(frame)} CSV rows."
        )
    manifest = {
        "task": args.task,
        "source_csv": str(csv_path),
        "source_csv_sha256": sha256_file(csv_path),
        "rows": len(frame),
        "graph_files": len(graph_files),
        "row_id_range": [0, len(frame) - 1],
        "atom_features": 94,
        "edge_features": 42,
        "max_length": args.max_length,
    }
    manifest_path = output_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))
    print("Saved", manifest_path)


if __name__ == "__main__":
    main()
