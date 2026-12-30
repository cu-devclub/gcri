#!/usr/bin/env python
"""Featurize an unlabeled external CSV with the exact PAGTN graph settings."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from dgllife.utils import PAGTNAtomFeaturizer, PAGTNEdgeFeaturizer, smiles_to_complete_graph
from rdkit import Chem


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


def scalar(value):
    if pd.isna(value):
        return None
    if isinstance(value, bool):
        return bool(value)
    return str(value)


def completed_cache_matches(output_dir: Path, source_hash: str, rows: int) -> bool:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pt_files = list(output_dir.glob("*.pt"))
    stems = {int(path.stem) for path in pt_files if path.stem.isdigit()}
    return (
        manifest.get("source_sha256") == source_hash
        and manifest.get("rows") == rows
        and manifest.get("task_order") == list(TASK_ORDER)
        and len(pt_files) == rows
        and stems == set(range(rows))
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default="data/external_validation/experimental_compounds_unique_for_prediction.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="data/featurized/external_validation_104_20260902",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_dir = Path(args.output_dir)
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)
    frame = pd.read_csv(csv_path).reset_index(drop=True)
    required = {"structure_id", "smiles"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if frame.empty:
        raise ValueError("External dataset is empty.")
    if frame["structure_id"].isna().any() or frame["structure_id"].duplicated().any():
        raise ValueError("structure_id must be present and unique for every row.")
    if frame["smiles"].isna().any():
        raise ValueError("External dataset contains missing SMILES.")

    source_hash = sha256_file(csv_path)
    if output_dir.exists():
        if completed_cache_matches(output_dir, source_hash, len(frame)):
            print(f"Complete matching feature cache already exists: {output_dir}")
            return
        raise FileExistsError(
            f"Refusing to mix or overwrite an incomplete/stale cache: {output_dir}"
        )
    output_dir.mkdir(parents=True)

    atom_featurizer = PAGTNAtomFeaturizer(atom_data_field="x")
    edge_featurizer = PAGTNEdgeFeaturizer(bond_data_field="edge_attr", max_length=5)
    canonical_smiles = []
    try:
        for row_id, row in frame.iterrows():
            smiles = str(row["smiles"]).strip()
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES at row {row_id}: {smiles!r}")
            canonical = Chem.MolToSmiles(mol, canonical=True)
            graph = smiles_to_complete_graph(
                canonical,
                add_self_loop=True,
                node_featurizer=atom_featurizer,
                edge_featurizer=edge_featurizer,
            )
            record = {
                "graph": graph,
                "labels": torch.zeros(len(TASK_ORDER), dtype=torch.float32),
                "masks": torch.zeros(len(TASK_ORDER), dtype=torch.float32),
                "row_id": int(row_id),
                "structure_id": str(row["structure_id"]),
                "smiles": canonical,
                "smiles_raw": smiles,
                "canonical_smiles": canonical,
                "connectivity_smiles": scalar(row.get("connectivity_smiles")),
                "InChI": scalar(row.get("inchi")),
                "inchikey": scalar(row.get("inchikey")),
                "compound_name": scalar(row.get("compound_names")),
                "review_required": scalar(row.get("review_required")),
            }
            torch.save(record, output_dir / f"{row_id}.pt")
            canonical_smiles.append(canonical)
            print(f"Featurized {row_id + 1}/{len(frame)}: {row['structure_id']}")
    except Exception:
        (output_dir / "INCOMPLETE.txt").write_text(
            "Featurization failed. Do not use this directory.\n", encoding="utf-8"
        )
        raise

    manifest = {
        "schema_version": 1,
        "purpose": "unlabeled_external_inference",
        "source_csv": str(csv_path.resolve()),
        "source_sha256": source_hash,
        "rows": len(frame),
        "task_order": list(TASK_ORDER),
        "graph_builder": "dgllife.utils.smiles_to_complete_graph",
        "add_self_loop": True,
        "atom_featurizer": "PAGTNAtomFeaturizer(atom_data_field='x')",
        "edge_featurizer": "PAGTNEdgeFeaturizer(bond_data_field='edge_attr', max_length=5)",
        "unique_canonical_smiles": len(set(canonical_smiles)),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Complete: {len(frame)} structures -> {output_dir}")
    print(f"Source SHA-256: {source_hash}")


if __name__ == "__main__":
    main()
