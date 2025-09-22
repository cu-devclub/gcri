#!/usr/bin/env python
import os
import pandas as pd
import torch
from dgllife.utils import (
    smiles_to_complete_graph,
    PAGTNAtomFeaturizer,
    PAGTNEdgeFeaturizer
)

def featurize_csv(csv_path, output_dir, featurizer_kwargs={"max_length": 5}):
    """
    Featurizes molecules from a CSV file and saves each as a .pt file.

    Each row in the CSV is expected to have the columns:
      - 'smiles'
      - 'ri' (label)
      - 'stratify_group'
    
    The featurized data (a dictionary with keys 'graph', 'ri', and 'stratify_group')
    is saved in output_dir using the row index as the filename.
    """
    # Read the CSV.
    df = pd.read_csv(csv_path)
    required_columns = {"smiles", "ri", "stratify_group"}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"CSV file {csv_path} must contain the columns: {required_columns}")
    
    # Ensure the output directory exists.
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize the featurizers.
    atom_featurizer = PAGTNAtomFeaturizer(atom_data_field='x')
    edge_featurizer = PAGTNEdgeFeaturizer(bond_data_field='edge_attr', **featurizer_kwargs)
    
    # Process each row.
    for idx, row in df.iterrows():
        smiles = row["smiles"]
        label = row["ri"]
        stratify_group = row["stratify_group"]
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
        
        # Save the featurized data.
        data = {"graph": graph, "ri": label, "stratify_group": stratify_group}
        save_path = os.path.join(output_dir, f"{idx}.pt")
        torch.save(data, save_path)
    print(f"Featurized data saved to {output_dir}")

def main():
    data_dir = "data"
    featurized_base_dir = os.path.join(data_dir, "featurized")
    os.makedirs(featurized_base_dir, exist_ok=True)
    
    # Process all CSV files in the data directory except the multitask CSV.
    for file in os.listdir(data_dir):
        if file.endswith(".csv") and file not in {"ALL-KVVAN-ISORAMP-G-C-P-TRAIN.csv", "debug_multitask.csv", "debug.csv"}:
            csv_path = os.path.join(data_dir, file)
            csv_basename = os.path.splitext(file)[0]
            output_dir = os.path.join(featurized_base_dir, csv_basename)
            print(f"Featurizing {csv_path} into {output_dir}...")
            featurize_csv(csv_path, output_dir)

if __name__ == "__main__":
    main()