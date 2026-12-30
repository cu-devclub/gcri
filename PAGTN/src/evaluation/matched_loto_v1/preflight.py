#!/usr/bin/env python
"""Verify the matched LOTO data, cache, runtime, and tracking using CPU only."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess

import certifi
import torch
import wandb
from pytorch_lightning import seed_everything

from protocol import (
    PROTOCOL, SEEDS, TASKS, atomic_json, build_case, load_case, load_manifest,
    load_primary_splits, read_json, read_label_masks, require, sha256,
)
from train_one import (
    MatchedDataset, collate, import_pinned, index_cache, instantiate,
    load_graph, parameter_digest, read_rows,
)


def verify_cases(manifest):
    masks = read_label_masks(manifest["dataset"])
    primary = load_primary_splits(manifest["combined_split"])
    for case in manifest["cases"]:
        planned = load_case(manifest, case)
        parts, counts, removed = build_case(masks, primary[case["fold"]], case["omitted"])
        require(planned == parts and counts == case["counts"] and removed == case["removed_zero_retained_labels"],
                f"Matched pool derived from different data: case {case['case_index']}")


def cpu_batch_test(manifest, cache):
    rows = read_rows(manifest["dataset"])
    paths = index_cache(cache, manifest, len(rows))
    case = max(manifest["cases"], key=lambda case: (case["sizes"]["train"], -case["case_index"]))
    pools = load_case(manifest, case)
    omitted = TASKS.index(case["omitted"])
    example = next(row_id for row_id in pools["train"] if rows[row_id][3][omitted])
    val_example = pools["validation"][0]
    # Also sample a terminal cache row to check indexing without running predictions on it.
    last_row = len(rows) - 1
    ids = {example, val_example, last_row}
    graphs = {idx: load_graph(paths[idx], idx, rows[idx]) for idx in ids}

    hashes = {}
    keys = {}
    loss_fn = import_pinned(manifest["model_source"], "matched_loto_preflight_model").masked_weighted_mse_loss
    arms = [
        run for run in manifest["runs"]
        if run["case_index"] == case["case_index"] and run["seed"] == SEEDS[0]
    ]
    require(len(arms) == 2, "Pilot pair missing")
    for run in arms:
        seed_everything(run["seed"], workers=True)
        model = instantiate(manifest["model_source"], run, case["counts"]["validation"])
        hashes[run["arm"]] = parameter_digest(model)
        keys[run["arm"]] = run["run_key"]
        hidden = omitted if run["arm"] == "omission" else None
        graph, targets, mask, _ = collate([MatchedDataset(rows, [example], graphs, hidden)[0]])
        require(int(mask[0, omitted]) == int(run["arm"] == "full"), "Training mask did not enforce omission")
        pred = model(graph)
        require(pred.shape == (1, len(TASKS)), "Eight-output PAGTN forward failed")
        pred.retain_grad()
        loss = loss_fn(pred, targets, mask, model.task_weights)
        require(bool(torch.isfinite(loss)), "Nonfinite paired CPU batch loss")
        loss.backward()
        require(bool(torch.isfinite(pred.grad).all()), "Nonfinite paired CPU gradients")
        if run["arm"] == "omission":
            require(float(pred.grad[0, omitted]) == 0.0, "Omitted output has a training gradient")
        val = MatchedDataset(rows, [val_example], graphs, omitted)[0]
        require(val[1][omitted] == 0 and val[2][omitted] == 0, "Validation mask retained omitted endpoint")
    require(hashes["full"] == hashes["omission"], "Pair does not start with identical parameter values")
    return {"cache_rows": len(paths), "pilot_case_index": case["case_index"], "pilot_fold": case["fold"],
            "pilot_omitted": case["omitted"], "pilot_seed": SEEDS[0], "pilot_run_keys": keys,
            "paired_initial_sha256": hashes["full"], "cpu_batch_test": "PASS"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "output-root", "graph-cache"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    graph_cache = args.graph_cache.resolve()
    root = args.output_root.resolve()
    receipt_path = root / "CPU_PREFLIGHT_PASS.json"
    require(root.name == "matched_loto_v1", "Use the dedicated matched_loto_v1 output directory")
    require(not (root / "runs").exists() and not (root / "smoke").exists(),
            "Preflight applies before this study starts")
    torch.set_num_threads(1)
    for filename in Path(__file__).parent.glob("*.py"):
        compile(filename.read_bytes(), str(filename), "exec")
    for filename in Path(__file__).parent.glob("*.sh"):
        subprocess.run(["bash", "-n", str(filename)], check=True, timeout=15)
    verify_cases(manifest)
    evidence = cpu_batch_test(manifest, graph_cache)
    os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()
    os.environ["SSL_CERT_FILE"] = certifi.where()
    try:
        authenticated = bool(wandb.Api(timeout=30).viewer)
    except Exception as exc:
        raise RuntimeError(f"W&B authentication failed ({type(exc).__name__})") from None
    require(authenticated, "W&B online authentication unavailable")
    versions = {
        name: str(getattr(importlib.import_module(name), "__version__", "unknown"))
        for name in ("torch", "pytorch_lightning", "dgl", "dgllife", "numpy", "pandas", "wandb")
    }
    receipt = {
        "status": "PASS", "protocol": PROTOCOL, "manifest_sha256": sha256(manifest_path),
        "graph_cache": str(graph_cache), "cache_manifest_sha256": sha256(graph_cache / "manifest.json"),
        "cases": len(manifest["cases"]), "runs": len(manifest["runs"]), **evidence,
        "wandb_authenticated": True, "versions": versions,
    }
    if receipt_path.exists():
        require(read_json(receipt_path) == receipt, "CPU receipt differs from this preflight")
    else:
        atomic_json(receipt_path, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
