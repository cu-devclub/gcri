#!/usr/bin/env python
"""Initialize or finalize every isolated nested candidate study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import optuna

from manage_studies import (
    candidate_identity,
    initialize_one,
    status_payload,
    storage_url,
)
from protocol import INTERNAL_TASK_ORDER, load_candidates, sha256, study_name


def specifications():
    for backbone in ("PAGTN", "DEEPGCN"):
        for fold in range(5):
            yield backbone, "MTL", fold, None
        for task in INTERNAL_TASK_ORDER:
            for fold in range(5):
                yield backbone, "STL", fold, task


def location(root: Path, backbone: str, mode: str, fold: int, task: str | None):
    relative = Path(backbone.lower()) / mode.lower() / f"fold_{fold}"
    if task:
        relative /= task
    directory = root.resolve() / relative
    return directory, directory / "study.sqlite3"


def read_status(
    root: Path, candidates: Path, backbone: str, mode: str,
    fold: int, task: str | None,
):
    directory, database = location(root, backbone, mode, fold, task)
    study = optuna.load_study(
        study_name=study_name(backbone, mode, fold, task),
        storage=storage_url(database),
    )
    return study, status_payload(
        study=study,
        database=database,
        candidates_path=candidates,
        backbone=backbone,
        mode=mode,
        fold=fold,
        task=task,
    ), directory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("initialize", "finalize"))
    parser.add_argument("--pagtn-root", type=Path, required=True)
    parser.add_argument("--deepgcn-root", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    marker = output.with_name("ALL_TUNING_FROZEN")
    if output == marker:
        parser.error("--output must name the inventory JSON, not the completion marker")
    candidates = args.candidates.resolve()
    load_candidates(candidates)
    roots = {
        "PAGTN": args.pagtn_root.resolve(),
        "DEEPGCN": args.deepgcn_root.resolve(),
    }
    rows = []
    incomplete = []
    for backbone, mode, fold, task in specifications():
        root = roots[backbone]
        _, database = location(root, backbone, mode, fold, task)
        if args.action == "initialize" and not database.is_file():
            status = initialize_one(
                root=root,
                candidates_path=candidates,
                backbone=backbone,
                mode=mode,
                fold=fold,
                task=task,
            )
            study, status, directory = read_status(
                root, candidates, backbone, mode, fold, task
            )
        else:
            if not database.is_file():
                raise FileNotFoundError(database)
            study, status, directory = read_status(
                root, candidates, backbone, mode, fold, task
            )
        counts = status["trial_counts"]
        failed_attempts = [
            {
                "trial_number": trial.number,
                "candidate_id": candidate_identity(trial),
                "params": trial.params,
                "user_attrs": trial.user_attrs,
            }
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.FAIL
        ]
        status["failed_attempt_count"] = len(failed_attempts)
        status["failed_attempts"] = failed_attempts

        if counts["RUNNING"] or counts["PRUNED"]:
            raise RuntimeError(
                f"Unsafe state for {status['study_name']}: {counts}"
            )
        if args.action == "initialize":
            if counts["FAIL"]:
                raise RuntimeError(
                    f"Initialization found failed attempts for "
                    f"{status['study_name']}: {counts}"
                )
            if counts["COMPLETE"] + counts["WAITING"] != 10:
                raise RuntimeError(
                    f"Candidate inventory changed for "
                    f"{status['study_name']}: {counts}"
                )
        else:
            if not status["ready_to_freeze"]:
                incomplete.append({
                    "study_name": status["study_name"],
                    "trial_counts": counts,
                    "states_by_candidate": status["states_by_candidate"],
                })
            else:
                # Failed execution attempts are retained as audit records. They
                # do not invalidate a study once every predefined candidate has
                # exactly one COMPLETE result and no work remains queued or
                # running. Optuna's best_trial selects only COMPLETE trials.
                if counts["COMPLETE"] != 10 or counts["WAITING"]:
                    raise RuntimeError(
                        f"Ready-to-freeze invariant failed for "
                        f"{status['study_name']}: {counts}"
                    )
                best = study.best_trial
                status["best_trial"] = best.number
                status["best_candidate_id"] = candidate_identity(best)
                status["best_value"] = best.value
                status["best_params"] = best.params
                (directory / "selection_manifest.json").write_text(
                    json.dumps(status, indent=2) + "\n", encoding="utf-8"
                )
        rows.append(status)

    payload = {
        "action": args.action,
        "study_count": len(rows),
        "complete_study_count": sum(row["ready_to_freeze"] for row in rows),
        "incomplete": incomplete,
        "studies": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    complete = args.action == "finalize" and not incomplete
    with TemporaryDirectory(dir=output.parent) as staging:
        staged_inventory = Path(staging) / output.name
        staged_inventory.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        if complete:
            staged_marker = Path(staging) / marker.name
            staged_marker.write_text(
                json.dumps({
                    "inventory": output.name,
                    "inventory_sha256": sha256(staged_inventory),
                    "complete_study_count": payload["complete_study_count"],
                }, indent=2) + "\n",
                encoding="utf-8",
            )
        staged_inventory.replace(output)
        if complete:
            staged_marker.replace(marker)

    if args.action == "initialize":
        for backbone in ("PAGTN", "DEEPGCN"):
            selected = [row for row in rows if row["backbone"] == backbone]
            manifest = output.parent / f"{backbone.lower()}_work.tsv"
            lines = []
            for index, row in enumerate(selected):
                lines.append(
                    "\t".join([
                        str(index), row["mode"], str(row["fold"]),
                        row["task"] or "-",
                    ])
                )
            manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "action": args.action,
        "study_count": len(rows),
        "complete_study_count": payload["complete_study_count"],
        "incomplete_count": len(incomplete),
        "output": str(output),
    }, indent=2))
    if incomplete:
        raise RuntimeError(f"{len(incomplete)} studies are not ready to freeze")


if __name__ == "__main__":
    main()

