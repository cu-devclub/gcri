#!/usr/bin/env python3
"""Use both fresh-fit PAGTN checkpoints for the 37-structure polar VDK panel."""
import argparse
import csv
import io
import math
from pathlib import Path

import train_pagtn as base
from train_frozen import SEED

STRUCTURE_SHA256 = "a985b9cd5d5a4f6278dc556a0fb9255779836e3ec83d125ea4a735f8fcbe60fc"
TASK = "P-VAN"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_panel(project):
    archive = project / "outputs/polar37_frozen_20261130_PbUP7z"
    structures = archive / "structures.csv"
    feature_dir = archive / "features"
    feature_manifest = feature_dir / "manifest.json"
    names = project / "data/polar_external_v1/external_panel.csv"
    manifest = base.read_json(feature_manifest)
    rows = read_csv(structures)
    metadata = read_csv(names)
    expected_ids = [f"POLAR-{i:03d}" for i in range(1, 38)]
    if (
        base.sha256(structures) != STRUCTURE_SHA256
        or manifest["source_sha256"] != STRUCTURE_SHA256
        or manifest["rows"] != len(expected_ids)
        or manifest["task_order"] != list(base.TASKS)
        or [row["structure_id"] for row in rows] != expected_ids
        or [row["structure_id"] for row in metadata] != expected_ids
        or any(row["smiles"] != info["smiles"] or not info["compound_name"] for row, info in zip(rows, metadata))
    ):
        raise ValueError("External structure, name, or graph-cache manifest mismatch")
    if {p.stem for p in feature_dir.glob("*.pt")} != {str(i) for i in range(len(rows))}:
        raise ValueError("The external feature cache has incomplete row coverage")
    return archive, feature_dir, metadata, {
        "external_structures_sha256": STRUCTURE_SHA256,
        "external_panel_metadata_sha256": base.sha256(names),
        "external_feature_manifest_sha256": base.sha256(feature_manifest),
    }


def fresh_checkpoints(root, protocol):
    results = {}
    for mode in base.MODES:
        path = root / "fits" / mode.lower() / f"seed_{SEED}"
        configuration = protocol["archived_configurations"][mode]
        result = base.candidate_result(path, protocol, mode, configuration["candidate_id"])
        name = result["best_checkpoint"]
        if Path(name).name != name:
            raise ValueError(f"Unexpected checkpoint path for {mode}")
        results[mode] = path / name, result["best_checkpoint_sha256"]
    return results


def historical_checkpoints(project, archive):
    mtl = base.read_json(archive / "mtl/prediction_provenance.json")
    stl = base.read_json(archive / "combined/prediction_provenance.json")["stl_checkpoints"][TASK]
    return {
        "MTL": (project / mtl["checkpoint"], mtl["checkpoint_sha256"]),
        "STL": (project / stl["path"], stl["sha256"]),
    }


def predict(protocol, checkpoints, feature_dir, rows):
    import dgl
    import torch

    torch.set_num_threads(2)
    graphs = []
    for i, row in enumerate(rows):
        payload = torch.load(feature_dir / f"{i}.pt", map_location="cpu", weights_only=False)
        graph = payload["graph"]
        if (
            payload["row_id"] != i
            or payload["structure_id"] != row["structure_id"]
            or payload["smiles_raw"] != row["smiles"]
            or graph.ndata["x"].shape[1] != 94
            or graph.edata["edge_attr"].shape[1] != 42
        ):
            raise ValueError(f"Unexpected feature payload for {row['structure_id']}")
        graphs.append(graph)

    predictions = {}
    for mode in base.MODES:
        checkpoint, expected_hash = checkpoints[mode]
        if base.sha256(checkpoint) != expected_hash:
            raise ValueError(f"Saved {mode} checkpoint hash mismatch")
        model = base.build_model(mode, protocol["archived_configurations"][mode], protocol).eval()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"], strict=True)
        del state
        values = []
        with torch.inference_mode():
            for offset in range(0, len(graphs), 4):
                batch = graphs[offset:offset + 4]
                result = model(dgl.batch(batch))
                expected_shape = (len(batch), len(base.TASKS)) if mode == "MTL" else (len(batch),)
                if tuple(result.shape) != expected_shape:
                    raise ValueError(f"Unexpected {mode} prediction shape: {tuple(result.shape)}")
                if mode == "MTL":
                    result = result[:, base.TASKS.index(TASK)]
                if not torch.isfinite(result).all():
                    raise ValueError(f"Nonfinite {mode} predictions")
                values.extend(result.tolist())
        predictions[f"pred_{mode.lower()}_{TASK}"] = values
        del model
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[2],
        help="PAGTN project directory containing the source and prediction inputs",
    )
    parser.add_argument("--run-root", type=Path, help="Directory containing the completed polar fits")
    parser.add_argument("--probe", action="store_true", help="Check inference against the original predictions")
    args = parser.parse_args()
    project = args.project.resolve()
    root = (args.run_root or project / "outputs/polar_external_frozen_v1").resolve()
    plan = root / "protocol.json"
    protocol = base.read_json(plan)
    if protocol["protocol"] != "polar_external_frozen_v1" or protocol["seed"] != SEED or protocol["stl_target"] != TASK:
        raise ValueError("Unexpected polar training protocol")
    source = project / "src"
    for key, file in (("mtl_model", "multi_task/model.py"), ("stl_model", "single_task/single_task_model_8task.py")):
        if base.sha256(source / file) != protocol["hashes"][key]:
            raise ValueError(f"Model source changed after training: {file}")
    archive, feature_dir, rows, identity = load_panel(project)
    base.prepare_sources(source)
    checkpoints = historical_checkpoints(project, archive) if args.probe else fresh_checkpoints(root, protocol)
    scores = predict(protocol, checkpoints, feature_dir, rows)

    if args.probe:
        reference = read_csv(archive / "combined/experimental_104_pagtn_mtl_stl_predictions_wide.csv")
        if [row["structure_id"] for row in reference] != [row["structure_id"] for row in rows]:
            raise ValueError("Probe reference has a different external compound order")
        difference = max(abs(values[i] - float(row[field])) for field, values in scores.items()
                         for i, row in enumerate(reference))
        if not math.isfinite(difference) or difference > 0.01:
            raise ValueError(f"Historical prediction regression: {difference:.6g} RI")
        print(f"CPU probe reproduced both historical P-VAN outputs on 37 compounds within {difference:.6g} RI.")
        return

    identity.update({
        "training_protocol_sha256": base.sha256(plan),
        "seed": SEED,
        "endpoint": TASK,
        "rows": len(rows),
        "checkpoints": {mode: {"path": str(path), "sha256": sha} for mode, (path, sha) in checkpoints.items()},
    })
    output = root / "predictions"
    output.mkdir(exist_ok=True)
    csv_path = output / "polar37_fresh_PAGTN_P_VDK_predictions.csv"
    marker = output / "prediction_provenance.json"
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=["structure_id", "compound_name", "smiles", *scores])
    writer.writeheader()
    writer.writerows(
        {**row, **{key: values[i] for key, values in scores.items()}}
        for i, row in enumerate(rows)
    )
    data = buffer.getvalue().encode("utf-8-sig")
    if csv_path.exists() and csv_path.read_bytes() != data:
        raise FileExistsError(f"Existing predictions differ from these checkpoints: {csv_path}")
    if not csv_path.exists():
        temporary = csv_path.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(csv_path)
    identity["predictions_sha256"] = base.sha256(csv_path)
    if marker.exists() and base.read_json(marker) != identity:
        raise FileExistsError(f"Existing prediction provenance differs: {marker}")
    base.write_json(marker, identity)
    print(f"Saved {len(rows)} verified polar VDK predictions for both models to {csv_path}")


if __name__ == "__main__":
    main()
