#!/usr/bin/env python
"""Run one matched LOTO pair serially on a single GPU allocation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from protocol import PROTOCOL, SEEDS, atomic_json, load_manifest, read_json, require, sha256
from status import (
    MAX_ATTEMPTS,
    PILOT_SEED,
    SAFE_ROLLOVER_SECONDS,
    case_at,
    check_run,
    pair_runs,
    pilot_case,
    require_pilot,
    require_preflight,
    require_same_initialization,
    stage_root,
    verify_pilot,
)

ROLLOVER_EXIT_CODE = 75
MIN_START_SECONDS = 600


@contextmanager
def output_lock(root):
    """Serialize the GPU pair lane for this experiment on Linux."""
    require(os.name == "posix", "GPU pair execution requires Linux")
    import fcntl

    with (root / "PAIR_EXECUTION.lock").open("a+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another matched LOTO pair is active in {root}") from exc
        yield handle.fileno()


def checked_gate(args, manifest, case):
    """Perform gate checks before training or updating progress."""
    require_preflight(args.manifest, args.output_root, args.graph_cache)
    if args.stage in ("smoke", "canary"):
        require(case["case_index"] == pilot_case(manifest)["case_index"] and args.seed == PILOT_SEED,
                "Smoke and canary must use the prescribed largest-pool case and seed 72")
    if args.stage in ("canary", "production"):
        require_pilot(args.manifest, manifest, args.output_root, args.graph_cache, "smoke")
    if args.stage == "production":
        require_pilot(args.manifest, manifest, args.output_root, args.graph_cache, "canary")


def trainer_command(args, run, remaining):
    return [
        sys.executable,
        str(Path(__file__).resolve().with_name("train_one.py")),
        "--manifest", str(args.manifest),
        "--output-root", str(args.output_root),
        "--graph-cache", str(args.graph_cache),
        "--run-index", str(run["run_index"]),
        "--stage", args.stage,
        "--num-workers", str(args.num_workers),
        "--rollover-seconds", str(remaining),
    ]


def run_in_allocation(command, timeout, lock_fd):
    """Keep the inherited lock valid if the pair launcher exits before the trainer."""
    with subprocess.Popen(command, start_new_session=True, pass_fds=(lock_fd,)) as process:
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                process.wait()
            raise RuntimeError(
                "Trainer exceeded the shared allocation deadline. Inspect its last checkpoint "
                "before authorizing another allocation."
            ) from None
        except KeyboardInterrupt:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            raise


def _record_progress(path, identity):
    if not path.exists():
        return {"identity": identity, "attempts": []}
    journal = read_json(path)
    require(journal["identity"] == identity, "Pair allocation journal belongs to other inputs")
    require(isinstance(journal["attempts"], list), "Invalid pair allocation journal")
    return journal


def execute_pair(args, manifest, case, lock_fd, run_process=run_in_allocation):
    """Execute a single externally allocated pair with durable, bounded resumptions."""
    started = time.monotonic()
    checked_gate(args, manifest, case)
    runs = pair_runs(manifest, case, args.seed)
    states = {run["run_index"]: check_run(args.manifest, args.output_root, case, run, args.stage)
              for run in runs}
    for state in states.values():
        require(state["status"] != "INVALID", f"Refusing to overwrite invalid artifacts: {state}")
    if all(state["status"] == "COMPLETE" for state in states.values()):
        require_same_initialization(states.values())
        if args.stage in ("smoke", "canary"):
            verify_pilot(args.manifest, manifest, args.output_root, args.graph_cache, args.stage)
        return 0

    root = stage_root(args.output_root, args.stage)
    progress_path = root / "pair_allocations" / f"case_{case['case_index']:02d}_seed_{args.seed}.json"
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    identity = {
        "protocol": PROTOCOL,
        "manifest_sha256": sha256(args.manifest),
        "graph_cache": str(args.graph_cache.resolve()),
        "namespace": "smoke" if args.stage == "smoke" else "real",
        "case_index": case["case_index"],
        "seed": args.seed,
        "run_indexes": [run["run_index"] for run in runs],
    }
    journal = _record_progress(progress_path, identity)
    require(len(journal["attempts"]) < args.max_attempts, "Bounded pair allocation budget exhausted")
    allocation = {
        "attempt": len(journal["attempts"]) + 1,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "shared_rollover_seconds": args.rollover_seconds,
        "stage": args.stage,
        "status": "RUNNING",
        "runs": {},
    }
    journal["attempts"].append(allocation)
    atomic_json(progress_path, journal)
    try:
        for run in runs:
            rid = run["run_index"]
            if states[rid]["status"] == "COMPLETE":
                allocation["runs"][str(rid)] = "SKIP_VERIFIED_COMPLETE"
                atomic_json(progress_path, journal)
                continue
            remaining = int(started + args.rollover_seconds - time.monotonic())
            if remaining < MIN_START_SECONDS:
                allocation["runs"][str(rid)] = "NOT_STARTED_THIS_ALLOCATION"
                allocation["status"] = "ROLLOVER"
                atomic_json(progress_path, journal)
                return ROLLOVER_EXIT_CODE
            allocation["runs"][str(rid)] = "RUNNING"
            atomic_json(progress_path, journal)
            exit_code = run_process(trainer_command(args, run, remaining), remaining, lock_fd)
            if exit_code == ROLLOVER_EXIT_CODE:
                allocation["runs"][str(rid)] = "ROLLOVER"
                allocation["status"] = "ROLLOVER"
                atomic_json(progress_path, journal)
                return exit_code
            require(exit_code == 0, f"Trainer failed for run {rid}, exit code {exit_code}")
            state = check_run(args.manifest, args.output_root, case, run, args.stage)
            require(state["status"] == "COMPLETE", f"Trainer exited without valid artifacts: {state}")
            states[rid] = state
            allocation["runs"][str(rid)] = "COMPLETE"
            atomic_json(progress_path, journal)
        require_same_initialization(states.values())
        if args.stage in ("smoke", "canary"):
            verify_pilot(args.manifest, manifest, args.output_root, args.graph_cache, args.stage)
        allocation["status"] = "COMPLETE"
        atomic_json(progress_path, journal)
        print(json.dumps({"status": "COMPLETE", "case_index": case["case_index"], "seed": args.seed}))
        return 0
    except (OSError, RuntimeError, ValueError, KeyboardInterrupt) as exc:
        allocation["status"] = "FAILED"
        allocation["reason"] = str(exc)
        atomic_json(progress_path, journal)
        raise


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--graph-cache", type=Path, required=True)
    ap.add_argument("--stage", required=True, choices=("smoke", "canary", "production"))
    ap.add_argument("--case-index", type=int, required=True)
    ap.add_argument("--seed", type=int, choices=SEEDS, required=True)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--rollover-seconds", type=int, default=SAFE_ROLLOVER_SECONDS)
    ap.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    return ap


def main():
    args = parser().parse_args()
    require(0 <= args.num_workers <= 7, "Num workers must fit the eight-CPU allocation")
    require(MIN_START_SECONDS <= args.rollover_seconds <= SAFE_ROLLOVER_SECONDS,
            "Unsupported shared allocation duration")
    require(1 <= args.max_attempts <= MAX_ATTEMPTS, "Unsupported pair allocation retry limit")
    args.manifest = args.manifest.resolve()
    args.output_root = args.output_root.resolve()
    args.graph_cache = args.graph_cache.resolve()
    manifest = load_manifest(args.manifest)
    case = case_at(manifest, args.case_index)
    require_preflight(args.manifest, args.output_root, args.graph_cache)
    with output_lock(args.output_root) as lock_fd:
        return execute_pair(args, manifest, case, lock_fd)


if __name__ == "__main__":
    raise SystemExit(main())
