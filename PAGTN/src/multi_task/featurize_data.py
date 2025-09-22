#!/usr/bin/env python
import os
import pandas as pd
import torch
from dgllife.utils import (
    smiles_to_complete_graph,
    PAGTNAtomFeaturizer,
    PAGTNEdgeFeaturizer
)

def featurize_multitask_csv(
    csv_path,
    output_dir,
    featurizer_kwargs={"max_length": 5}
):
    """
    Featurizes a multi-task CSV (with columns for 4 tasks + their masks),
    and saves each row's data as a .pt file.

    The CSV is expected to contain at least:
      - 'smiles'
      - 'NP-KV_value', 'NP-KV'
      - 'P-KV_value',  'P-KV'
      - 'NP-VAN_value','NP-VAN'
      - 'P-VAN_value', 'P-VAN'
      - 'stratify_group'
    """
    df = pd.read_csv(csv_path)
    required_columns = {
        "smiles",
        "NP-KV_value", "NP-KV",
        "P-KV_value",  "P-KV",
        "NP-VAN_value","NP-VAN",
        "P-VAN_value", "P-VAN",
        "stratify_group"
    }
    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"CSV file {csv_path} must contain columns: {required_columns}"
        )

    # Create output directory if needed
    os.makedirs(output_dir, exist_ok=True)

    # Initialize featurizers
    atom_featurizer = PAGTNAtomFeaturizer(atom_data_field='x')
    edge_featurizer = PAGTNEdgeFeaturizer(
        bond_data_field='edge_attr',
        **featurizer_kwargs
    )

    for idx, row in df.iterrows():
        smiles = row["smiles"]
        try:
            graph = smiles_to_complete_graph(
                smiles,
                add_self_loop=True,
                node_featurizer=atom_featurizer,
                edge_featurizer=edge_featurizer
            )
        except Exception as e:
            print(f"Error processing SMILES '{smiles}' at row {idx}: {e}")
            continue

        # Build the label vector in order: [NP-KV_value, P-KV_value, NP-VAN_value, P-VAN_value]
        # If the value is missing, fill it with 0.0
        label_np_kv = row['NP-KV_value'] if not pd.isna(row['NP-KV_value']) else 0.0
        label_p_kv  = row['P-KV_value']  if not pd.isna(row['P-KV_value'])  else 0.0
        label_np_van= row['NP-VAN_value']if not pd.isna(row['NP-VAN_value']) else 0.0
        label_p_van = row['P-VAN_value'] if not pd.isna(row['P-VAN_value'])  else 0.0
        labels = [label_np_kv, label_p_kv, label_np_van, label_p_van]

        # Build the mask vector in order: [NP-KV, P-KV, NP-VAN, P-VAN]
        # If the mask is missing, set it to 0.0
        mask_np_kv = float(row['NP-KV']) if not pd.isna(row['NP-KV']) else 0.0
        mask_p_kv  = float(row['P-KV'])  if not pd.isna(row['P-KV'])  else 0.0
        mask_np_van= float(row['NP-VAN'])if not pd.isna(row['NP-VAN'])else 0.0
        mask_p_van = float(row['P-VAN']) if not pd.isna(row['P-VAN']) else 0.0
        masks = [mask_np_kv, mask_p_kv, mask_np_van, mask_p_van]

        stratify_group = row["stratify_group"]  # e.g. 'unbrch_alkane', etc.

        data_dict = {
            "graph": graph,
            "labels": torch.tensor(labels, dtype=torch.float32),
            "masks": torch.tensor(masks, dtype=torch.float32),
            "smiles": smiles,
            "stratify_group": stratify_group
        }

        save_path = os.path.join(output_dir, f"{idx}.pt")
        torch.save(data_dict, save_path)

    print(f"Featurized data saved to {output_dir}")

def main():
    data_dir = "data"
    featurized_base_dir = os.path.join(data_dir, "featurized")
    os.makedirs(featurized_base_dir, exist_ok=True)

    # Example: We'll specifically featurize the multi-task CSV
    mtl_csv_filename = "ALL-KVVAN-ISORAMP-G-C-P-TRAIN.csv"
    csv_path = os.path.join(data_dir, mtl_csv_filename)

    # Decide on the output directory name
    output_dir = os.path.join(featurized_base_dir, os.path.splitext(mtl_csv_filename)[0])
    print(f"Featurizing {csv_path} into {output_dir}...")
    featurize_multitask_csv(csv_path, output_dir)

if __name__ == "__main__":
    main()