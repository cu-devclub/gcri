"""Extend the archived external connectivity holdout to the polar panel."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from rdkit.Chem.inchi import InchiToInchiKey

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return reader.fieldnames, list(reader)

def csv_bytes(columns, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")

def sha256(content):
    return hashlib.sha256(content).hexdigest()

def write_bytes_once(path, value):
    if path.exists() and path.read_bytes() != value:
        raise FileExistsError(f"{path} differs from this preparation.")
    if not path.exists():
        path.write_bytes(value)

def write_json(path, payload):
    data = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    write_bytes_once(path, data)


def prepare_development(prior_data, prior_split, prior_panel, polar_panel, output):
    """Keep the original assignments for compounds outside both external panels."""
    prior_hash = sha256(prior_data.read_bytes())
    archived = json.loads(prior_split.read_text(encoding="utf-8"))
    assert prior_hash == archived["dataset_sha256"] == "3b8a308778480b5de15c79702a641c1cc6b7320a3532afdbfc1e1b909aae8b09"
    assert len(archived["folds"]) == 1
    fold = archived["folds"][0]
    train_old = set(fold["train_row_ids"])
    val_old = set(fold["val_row_ids"])

    columns, rows = read_csv(prior_data)
    _, polar = read_csv(polar_panel)
    _, earlier = read_csv(prior_panel)
    assert len(rows) == 45626 and train_old.isdisjoint(val_old)
    assert train_old | val_old == set(range(len(rows)))
    assert len(polar) == 37 and len(earlier) == 104
    polar_names = {row["connectivity_key"]: row["compound_name"] for row in polar}
    earlier_keys = {row["inchikey"][:14] for row in earlier}
    assert len(polar_names) == 37
    assert all(InchiToInchiKey(row["inchi"])[:14] == row["connectivity_key"] for row in polar)
    tasks = archived["task_order"]

    retained = []
    excluded = []
    source_rows = []
    train = []
    val = []
    keys = []
    for old_id, row in enumerate(rows):
        full_key = InchiToInchiKey(row["inchi"])
        assert full_key and len(full_key) == 27
        key = full_key[:14]
        assert key not in earlier_keys
        partition = "training" if old_id in train_old else "validation"
        if key in polar_names:
            excluded.append({
                "archived_row_id": old_id,
                "archived_partition": partition,
                "polar_compound": polar_names[key],
                "dataset_compound": row["compound_name"],
                "inchikey": full_key,
                "connectivity_key": key,
                "observed_endpoints": "|".join(task for task in tasks if int(row[task])),
            })
            continue
        new_id = len(retained)
        retained.append(row)
        keys.append(key)
        source_rows.append({"row_id": new_id, "archived_row_id": old_id})
        (train if partition == "training" else val).append(new_id)

    assert len(excluded) == 29
    assert len({row["connectivity_key"] for row in excluded}) == 24
    assert len(retained) == 45597
    assert len(train) == 41035 and len(val) == 4562
    assert set(keys).isdisjoint(earlier_keys | polar_names.keys())
    assert sorted(train + val) == list(range(len(retained)))

    def counts(ids):
        return {task: sum(int(retained[i][task]) for i in ids) for task in tasks}

    train_counts = counts(train)
    val_counts = counts(val)
    assert min(train_counts.values()) > 0 and min(val_counts.values()) > 0

    output.mkdir(parents=True, exist_ok=True)
    dataset_bytes = csv_bytes(columns, retained)
    dataset_hash = sha256(dataset_bytes)
    write_bytes_once(output / "development.csv", dataset_bytes)
    write_bytes_once(output / "archived_feature_row_map.csv", csv_bytes(["row_id", "archived_row_id"], source_rows))
    write_bytes_once(output / "excluded_polar_rows.csv", csv_bytes(list(excluded[0]), excluded))
    write_json(output / "development_90_10.json", {
        "schema_version": 1,
        "split_type": "final_90_10",
        "dataset_csv": "data/polar_external_v1/development.csv",
        "dataset_sha256": dataset_hash,
        "total_rows": len(retained),
        "seed": archived["seed"],
        "val_fraction": archived["val_fraction"],
        "stratify_column": archived["stratify_column"],
        "assignment": "Retained rows keep the archived 90/10 assignment.",
        "task_order": tasks,
        "total_label_counts": {task: train_counts[task] + val_counts[task] for task in tasks},
        "folds": [{
            "fold_idx": 0,
            "fold": 0,
            "train_row_ids": train,
            "val_row_ids": val,
            "inner_train_row_ids": train,
            "inner_val_row_ids": val,
            "outer_test_row_ids": [],
            "train_label_counts": train_counts,
            "val_label_counts": val_counts,
            "inner_train_label_counts": train_counts,
            "inner_val_label_counts": val_counts,
        }],
    })
    provenance = {
        "source_dataset_sha256": prior_hash,
        "source_split_sha256": sha256(prior_split.read_bytes()),
        "previous_external_structures_sha256": sha256(prior_panel.read_bytes()),
        "polar_structure_audit_sha256": sha256(polar_panel.read_bytes()),
        "filtered_dataset_sha256": dataset_hash,
        "rows": {"old": len(rows), "retained": len(retained), "training": len(train), "validation": len(val)},
        "excluded_rows_by_partition": dict(Counter(row["archived_partition"] for row in excluded)),
        "polar_compounds_with_additional_exclusions": 24,
        "prior_panel_connectivity_matches_remaining": 0,
        "polar_panel_connectivity_matches_remaining": 0,
        "training_label_counts": train_counts,
        "validation_label_counts": val_counts,
        "polar_endpoint_assumption": "Polar Van den Dool and Kratz; verify before experimental scoring.",
    }
    write_json(output / "preparation_provenance.json", provenance)
    print(json.dumps(provenance, indent=2))


def main():
    here = Path(__file__).resolve().parent
    previous = here.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-csv",
        type=Path,
        default=previous / "nist_external_overlap_audit" /
        "multi_task_8RI_NIST_midpolar_no_external_connectivity_20260902.csv",
        help="Development CSV used for the semi-nonpolar evaluation",
    )
    parser.add_argument(
        "--source-split", type=Path, default=here / "archived_90_10.json",
        help="Original 90/10 split JSON for the development CSV",
    )
    parser.add_argument(
        "--prior-panel",
        type=Path,
        default=previous / "prepared_external_compounds" /
        "experimental_compounds_unique_for_prediction.csv",
        help="Structures excluded from the original external evaluation",
    )
    parser.add_argument(
        "--polar-panel",
        type=Path,
        default=previous / "polar37_reuse_audit_20261130" /
        "polar37_identity_similarity.csv",
        help="Structure identifiers for the 37 polar analytes",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=here,
        help="Directory for the screened development CSV, split, and audit files",
    )
    args = parser.parse_args()
    prepare_development(
        args.source_csv, args.source_split, args.prior_panel, args.polar_panel, args.output_dir
    )


if __name__ == "__main__":
    main()
