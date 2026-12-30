"""Inspect matched LOTO outputs and verify the disposable smoke and real canary."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from protocol import ARMS, PROTOCOL, SEEDS, load_case, load_manifest, read_json, require, sha256, atomic_json

PILOT_SEED = 72
SAFE_ROLLOVER_SECONDS = 25200
MAX_ATTEMPTS = 4
MAX_GPU_ALLOCATED_BYTES = 20 * 1024**3
PILOT_MARKERS = {"smoke": "SMOKE_PASS.json", "canary": "CANARY_PASS.json"}


def pilot_case(manifest):
    """Exercise the largest shared training pool first, with a stable tie-break."""
    return max(
        manifest["cases"],
        key=lambda case: (len(load_case(manifest, case)["train"]), -case["case_index"]),
    )


def case_at(manifest, case_index):
    cases = [case for case in manifest["cases"] if case["case_index"] == case_index]
    require(len(cases) == 1, f"Unknown or duplicate case index {case_index}")
    return cases[0]


def pair_runs(manifest, case, seed):
    require(seed in SEEDS, f"Unknown seed {seed}")
    runs = [
        run for run in manifest["runs"]
        if run["case_index"] == case["case_index"] and run["seed"] == seed
    ]
    require(len(runs) == len(ARMS) and {run["arm"] for run in runs} == set(ARMS),
            "Matched case must have exactly one run per arm")
    require(all(run["omitted"] == case["omitted"] and run["fold"] == case["fold"] for run in runs),
            "Run identity differs from its matched case")
    require(len({run["selected_config_sha256"] for run in runs}) == 1,
            "Paired arms must share one selected configuration")
    return sorted(runs, key=lambda run: tuple(ARMS).index(run["arm"]))


def stage_root(output_root, stage):
    return Path(output_root) / "smoke" if stage == "smoke" else Path(output_root)


def run_directory(output_root, run, stage):
    key = run["run_key"]
    require(bool(key) and Path(key).name == key and key not in (".", ".."), "Unsafe run key")
    return stage_root(output_root, stage) / "runs" / key


def require_preflight(manifest_path, output_root, graph_cache):
    marker = read_json(Path(output_root) / "CPU_PREFLIGHT_PASS.json")
    require(marker["protocol"] == PROTOCOL and marker["status"] == "PASS",
            "CPU preflight has not passed")
    require(marker["manifest_sha256"] == sha256(manifest_path),
            "CPU preflight marker refers to another manifest")
    require(marker["graph_cache"] == str(Path(graph_cache).resolve())
            and marker["cache_manifest_sha256"] == sha256(Path(graph_cache) / "manifest.json"),
            "Graph cache differs from the CPU-preflight cache")


def _verified_checkpoint(metrics, field, out, root):
    path = Path(metrics[field])
    require(path.is_absolute() and path.is_file(), f"Missing absolute {field} path")
    resolved = path.resolve()
    directory = out.resolve() / "checkpoints"
    require(directory.is_relative_to(root) and resolved.parent == directory,
            f"{field} is outside the run's checkpoint directory")
    require(resolved.name == "last.ckpt" if field == "resume_checkpoint"
            else resolved.name.startswith("best-") and resolved.suffix == ".ckpt",
            f"{field} has an unexpected filename")
    require(sha256(path) == metrics[field + "_sha256"], f"{field} checksum differs")
    return resolved


def _verify_prediction_counts(path, expected_counts):
    counts = dict.fromkeys(expected_counts, 0)
    seen = set()
    with path.open("r", encoding="utf-8-sig", newline="") as infile:
        for row in csv.DictReader(infile):
            key = int(row["row_id"]), row["task"]
            require(key[1] in counts and key not in seen and bool(row["inchi"]),
                    "Prediction identity is unknown or duplicated")
            require(all(math.isfinite(float(row[field])) for field in ("y_true", "y_pred")),
                    "Nonfinite prediction or target")
            seen.add(key)
            counts[key[1]] += 1
    require(bool(seen) and counts == expected_counts,
            "Retained-endpoint prediction counts differ from the frozen split")


def check_run(manifest_path, output_root, case, run, stage):
    """Validate a finished run before reusing it. An unfinished run may have a checkpoint."""
    result = {"run_index": run["run_index"], "run_key": run["run_key"]}
    try:
        out = run_directory(output_root, run, stage)
        metric_path = out / "metrics.json"
        if not metric_path.is_file():
            return {**result, "status": "INCOMPLETE"}
        metrics = read_json(metric_path)
        smoke = stage == "smoke"
        require(metrics["protocol"] == PROTOCOL, "Unexpected result protocol")
        require(metrics["status"] == ("SMOKE_COMPLETE" if smoke else "COMPLETE"),
                "Stage-specific completion status differs")
        require(metrics["outer_test_evaluated"] is (not smoke), "Evaluation partition differs from stage")
        for field in ("run_index", "run_key", "case_index", "omitted", "fold", "seed", "arm", "selected_config_sha256"):
            require(metrics[field] == run[field], f"Result identity differs in {field}")
        require(metrics["manifest_sha256"] == sha256(manifest_path), "Result manifest differs")
        require(metrics["split_sha256"] == case["split_sha256"], "Result split differs")
        require(metrics["validation_counts"] == case["counts"]["validation"],
                "Observed validation coverage differs from common seven-endpoint mask")
        require(metrics["wandb_mode"] == "online" and isinstance(metrics["wandb_run_url"], str)
                and metrics["wandb_run_url"].startswith("https://"), "Online W&B evidence is missing")
        epochs = metrics["epochs_completed"]
        require(type(epochs) is int and (epochs == 1 if smoke else 50 <= epochs <= 200),
                "Completed epoch count is inconsistent with the stage")
        allocated = metrics["peak_gpu_allocated_bytes"]
        require(type(allocated) is int and 0 < allocated < MAX_GPU_ALLOCATED_BYTES,
                "Missing or out-of-bounds GPU memory evidence")
        root = stage_root(output_root, stage).resolve()
        best = _verified_checkpoint(metrics, "best_checkpoint", out, root)
        resume = _verified_checkpoint(metrics, "resume_checkpoint", out, root)
        require(best != resume, "Best and resumable checkpoints must be distinct")
        prediction_path = out / "predictions.csv"
        require(prediction_path.is_file() and sha256(prediction_path) == metrics["predictions_sha256"],
                "Predictions are missing or changed")
        _verify_prediction_counts(prediction_path, case["counts"]["validation" if smoke else "test"])
        init_digest = metrics["initial_parameter_sha256"]
        require(isinstance(init_digest, str) and len(init_digest) == 64
                and all(char in "0123456789abcdef" for char in init_digest),
                "Initial parameter checksum is missing or invalid")
        selected_mae = metrics["validation_macro_mae"]
        require(math.isfinite(selected_mae) and selected_mae >= 0, "Invalid selected validation MAE")
        return {
            **result,
            "status": "COMPLETE",
            "metrics_sha256": sha256(metric_path),
            "epochs_completed": epochs,
            "peak_gpu_allocated_bytes": allocated,
            "initial_parameter_sha256": init_digest,
            "wandb_run_url": metrics["wandb_run_url"],
        }
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        return {**result, "status": "INVALID", "reason": str(exc)}


def require_same_initialization(pair_states):
    states = tuple(pair_states)
    require(len(states) == len(ARMS) and all(state["status"] == "COMPLETE" for state in states),
            "Initialization can only be compared for a complete two-arm pair")
    require(len({state["initial_parameter_sha256"] for state in states}) == 1,
            "Matched arms did not start from identical parameter tensors")


def _pilot_timing(out, completed_epochs):
    lines = (out / "epoch_evidence.jsonl").read_text(encoding="utf-8").splitlines()
    evidence = [json.loads(line) for line in lines if line.strip()]
    require(bool(evidence), "Pilot has no completed GPU epoch evidence")
    observed = {}
    for row in evidence:
        epoch = row["epoch"]
        duration = row["epoch_seconds"]
        peak = row["gpu_peak_bytes"]
        mae = row["validation_macro_mae"]
        require(type(epoch) is int and epoch >= 0, "Invalid epoch identifier")
        require(math.isfinite(duration) and 0 < duration < SAFE_ROLLOVER_SECONDS - 300,
                "Epoch duration is invalid or exceeds safe allocation time")
        require(type(peak) is int and 0 < peak < MAX_GPU_ALLOCATED_BYTES,
                "Completed epoch lacks valid GPU memory evidence")
        require(math.isfinite(mae) and mae >= 0, "Completed epoch lacks finite validation MAE")
        observed[epoch] = float(duration)
    allowed = (set(range(completed_epochs)), set(range(1, completed_epochs + 1)))
    require(set(observed) in allowed, "Completed epoch timing coverage differs from checkpoint metrics")
    return statistics.median(observed.values())


def _pilot_identity(manifest_path, graph_cache, case, stage):
    return {
        "protocol": PROTOCOL,
        "status": "PASS",
        "stage": stage,
        "manifest_sha256": sha256(manifest_path),
        "graph_cache": str(Path(graph_cache).resolve()),
        "case_index": case["case_index"],
        "seed": PILOT_SEED,
    }


def require_pilot(manifest_path, manifest, output_root, graph_cache, stage):
    """Require a pilot marker and its original metric receipts without rehashing all checkpoints."""
    case = pilot_case(manifest)
    root = Path(output_root)
    marker = read_json(root / PILOT_MARKERS[stage])
    for key, value in _pilot_identity(manifest_path, graph_cache, case, stage).items():
        require(marker[key] == value, f"Stale {stage} pass marker field {key}")
    runs = pair_runs(manifest, case, PILOT_SEED)
    receipts = marker["runs"]
    require(set(receipts) == {run["run_key"] for run in runs}, "Pilot arm receipts differ")
    for run in runs:
        path = run_directory(root, run, stage) / "metrics.json"
        require(sha256(path) == receipts[run["run_key"]]["metrics_sha256"],
                f"{stage} metric receipt changed after the gate passed")
    return marker


def verify_pilot(manifest_path, manifest, output_root, graph_cache, stage):
    """Write a gate only after fully verifying both arms of the prescribed pilot."""
    require(stage in PILOT_MARKERS, "Only smoke and canary produce pilot gates")
    root = Path(output_root)
    require_preflight(manifest_path, root, graph_cache)
    if stage == "canary":
        require_pilot(manifest_path, manifest, root, graph_cache, "smoke")
    case = pilot_case(manifest)
    receipts = {}
    for run in pair_runs(manifest, case, PILOT_SEED):
        state = check_run(manifest_path, root, case, run, stage)
        require(state["status"] == "COMPLETE", f"{stage} arm did not verify: {state}")
        med = _pilot_timing(run_directory(root, run, stage), state["epochs_completed"])
        receipts[run["run_key"]] = {**state, "median_epoch_seconds": med}
    require_same_initialization(receipts.values())
    marker = {**_pilot_identity(manifest_path, graph_cache, case, stage), "runs": receipts}
    if stage == "canary":
        estimate = sum(item["median_epoch_seconds"] * 200 for item in receipts.values())
        require(estimate <= SAFE_ROLLOVER_SECONDS * MAX_ATTEMPTS,
                "Projected 200-epoch pair requires more time than bounded recovery allows")
        marker["estimated_200_epoch_pair_seconds"] = estimate
    atomic_json(root / PILOT_MARKERS[stage], marker)
    return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--graph-cache", type=Path, required=True)
    parser.add_argument("--verify-pilot", choices=tuple(PILOT_MARKERS))
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if args.verify_pilot:
        print(json.dumps(verify_pilot(args.manifest, manifest, args.output_root,
                                      args.graph_cache, args.verify_pilot), indent=2))
        return 0
    case = pilot_case(manifest)
    cases = {item["case_index"]: item for item in manifest["cases"]}
    states = [
        check_run(args.manifest, args.output_root, cases[run["case_index"]], run, "production")
        for run in manifest["runs"]
    ]
    completed = [entry["run_index"] for entry in states if entry["status"] == "COMPLETE"]
    invalid = [entry for entry in states if entry["status"] == "INVALID"]
    print(json.dumps({
        "manifest_sha256": sha256(args.manifest),
        "pilot": {"case_index": case["case_index"], "omitted": case["omitted"], "fold": case["fold"], "seed": PILOT_SEED},
        "expected": len(states),
        "complete": len(completed),
        "complete_run_indexes": completed,
        "incomplete": len(states) - len(completed) - len(invalid),
        "invalid": invalid,
        "marker_files_present": {name: (args.output_root / file).is_file() for name, file in PILOT_MARKERS.items()},
    }, indent=2))
    return int(bool(invalid))


if __name__ == "__main__":
    raise SystemExit(main())
