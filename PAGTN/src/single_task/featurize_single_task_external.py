#!/usr/bin/env python

import os
import pandas as pd
import torch

from rdkit import Chem
from dgllife.utils import (
    smiles_to_complete_graph,
    PAGTNAtomFeaturizer,
    PAGTNEdgeFeaturizer,
)


def sanitize_smiles(s: str) -> str:
    if s is None:
        return ""

    s = str(s).strip()
    s = s.encode("ascii", errors="ignore").decode("ascii")
    s = "".join(s.split())

    while s.endswith("."):
        s = s[:-1]

    while s.endswith("/") or s.endswith("\\"):
        s = s[:-1]

    return s


def rdkit_parse(smiles: str):
    if not smiles:
        return None, None, "empty"

    try:
        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            return None, None, "MolFromSmiles returned None"

        canonical_smiles = Chem.MolToSmiles(mol, canonical=True)
        return mol, canonical_smiles, None

    except Exception as e:
        return None, None, f"RDKit exception: {e}"


def featurize_single_task_external_csv(
    csv_path,
    output_dir,
    featurizer_kwargs={"max_length": 5},
):
    try:
        df = pd.read_csv(csv_path, encoding="utf-8")
    except UnicodeDecodeError:
        print("[WARN] UTF-8 failed. Trying latin1 encoding...")
        df = pd.read_csv(csv_path, encoding="latin1")

        if "smiles" not in df.columns:
            raise ValueError(f"CSV file {csv_path} must contain a 'smiles' column.")

    os.makedirs(output_dir, exist_ok=True)

    atom_featurizer = PAGTNAtomFeaturizer(atom_data_field="x")
    edge_featurizer = PAGTNEdgeFeaturizer(
        bond_data_field="edge_attr",
        **featurizer_kwargs,
    )

    bad_rows = []
    kept = 0

    metadata_cols = [
        "Compound Name",
        "compound_name",
        "Standard name",
        "name",
        "Name",
        "InChI",
        "inchi",
        "CAS",
        "cas",
    ]

    for idx, row in df.iterrows():
        raw = row.get("smiles", "")
        s0 = "" if pd.isna(raw) else str(raw)
        s1 = sanitize_smiles(s0)

        mol, can, err = rdkit_parse(s0.strip())

        if mol is None:
            mol, can, err2 = rdkit_parse(s1)

            if mol is None:
                bad_rows.append({
                    "row": idx,
                    "compound_name": row.get("Compound Name", row.get("compound_name", "")),
                    "smiles_raw": s0,
                    "smiles_sanitized": s1,
                    "reason": err2 or err or "invalid smiles",
                })
                continue

        try:
            graph = smiles_to_complete_graph(
                can,
                add_self_loop=True,
                node_featurizer=atom_featurizer,
                edge_featurizer=edge_featurizer,
            )

            if graph is None:
                bad_rows.append({
                    "row": idx,
                    "compound_name": row.get("Compound Name", row.get("compound_name", "")),
                    "smiles_raw": s0,
                    "smiles_sanitized": s1,
                    "reason": "smiles_to_complete_graph returned None",
                })
                continue

        except Exception as e:
            bad_rows.append({
                "row": idx,
                "compound_name": row.get("Compound Name", row.get("compound_name", "")),
                "smiles_raw": s0,
                "smiles_sanitized": s1,
                "reason": f"graph exception: {e}",
            })
            continue

        data_dict = {
            "graph": graph,
            "ri": 0.0,
            "stratify_group": "external",
            "smiles": can,
            "smiles_raw": s0,
        }

        for col in metadata_cols:
            if col in df.columns:
                data_dict[col] = row[col]

        torch.save(data_dict, os.path.join(output_dir, f"{idx}.pt"))
        kept += 1

    if bad_rows:
        bad_df = pd.DataFrame(bad_rows)
        bad_path = os.path.join(output_dir, "bad_smiles_report.csv")
        bad_df.to_csv(bad_path, index=False)
        print(f"[WARN] {len(bad_rows)} rows skipped due to invalid SMILES.")
        print(f"[WARN] Bad SMILES report saved to: {bad_path}")

    print(f"Featurized {kept} rows saved to {output_dir}")


def main():
    # ============================================================
    # Change only this filename when you use a different CSV.
    # The CSV should be placed inside data/
    # ============================================================
    data_dir = "data"
    single_task_external_csv_filename = "Experimental_45_compounds.csv"

    featurized_base_dir = os.path.join(data_dir, "featurized", "single-tasks")
    output_suffix = "_single_task_external"
    # ============================================================

    csv_path = os.path.join(data_dir, single_task_external_csv_filename)

    output_dir = os.path.join(
        featurized_base_dir,
        os.path.splitext(single_task_external_csv_filename)[0] + output_suffix,
    )

    print(f"Featurizing {csv_path} into {output_dir}...")
    featurize_single_task_external_csv(csv_path, output_dir)


if __name__ == "__main__":
    main()
