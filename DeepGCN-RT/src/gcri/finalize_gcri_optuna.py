#!/usr/bin/env python
"""Validate and freeze the eight DeepGCN-RT endpoint tuning studies."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import optuna

from gcri_data import TASKS, sha256
from tune_gcri_optuna import search_space


DISPLAY_TASKS = ("NP-KV", "SP-KV", "MP-KV", "P-KV", "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN")
assert set(DISPLAY_TASKS) == set(TASKS)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=("broad", "pagtn-matched", "pagtn-matched-noprune"), default="broad")
    parser.add_argument("--tuning-root", type=Path, default=Path("outputs/tuning"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/tuning/deepgcn_rt_tuning_finalized_manifest.json"),
    )
    parser.add_argument("--target-complete-trials", type=int, default=30)
    parser.add_argument(
        "--study-name-template", default="DeepGCN_RT_{task}_CONTROLLED_V1"
    )
    args = parser.parse_args()
    if args.protocol == "pagtn-matched-noprune" and not (
        args.study_name_template.endswith("_NOPRUNE_V2")
        and "noprune_v2" in str(args.tuning_root)
        and "noprune_v2" in str(args.output)
    ):
        raise ValueError("No-pruning finalization requires isolated V2 study and paths")

    payload = {
        "status": "FINALIZED",
        "model": (
            "DeepGCN-STL matched"
            if args.protocol in {"pagtn-matched", "pagtn-matched-noprune"}
            else "method-specific tuned DeepGCN-RT"
        ),
        "protocol": args.protocol,
        "pruner": "NopPruner" if args.protocol == "pagtn-matched-noprune" else "MedianPruner" if args.protocol == "pagtn-matched" else "NopPruner",
        "selection_metric": "validation_mae",
        "target_complete_trials_per_endpoint": args.target_complete_trials,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "upstream_commit": Path("UPSTREAM_COMMIT").read_text().strip(),
        "tuning_source": "src/gcri/tune_gcri_optuna.py",
        "tuning_source_sha256": sha256(Path("src/gcri/tune_gcri_optuna.py")),
        "tasks": {},
    }
    errors = []
    for task in DISPLAY_TASKS:
        task_dir = args.tuning_root.resolve() / task
        database = task_dir / "study.sqlite3"
        status_path = task_dir / "study_status.json"
        selection_path = task_dir / "selection_manifest.json"
        study_name = args.study_name_template.format(task=task)
        if not database.exists():
            errors.append(f"{task}: missing {database}")
            continue
        study = optuna.load_study(
            study_name=study_name, storage=f"sqlite:///{database}"
        )
        counts = {
            state.name: sum(trial.state == state for trial in study.trials)
            for state in optuna.trial.TrialState
        }
        if counts["COMPLETE"] < args.target_complete_trials:
            errors.append(
                f"{task}: {counts['COMPLETE']} COMPLETE; "
                f"requires {args.target_complete_trials}"
            )
        if counts["RUNNING"] or counts["WAITING"]:
            errors.append(f"{task}: active trial states remain: {counts}")
        if args.protocol == "pagtn-matched-noprune" and counts["PRUNED"]:
            errors.append(f"{task}: no-pruning study contains PRUNED trials: {counts}")
        if counts["COMPLETE"]:
            checkpoint = Path(study.best_trial.user_attrs.get("best_checkpoint", ""))
            trial_config = Path(study.best_trial.user_attrs.get("trial_config", ""))
            for required in (status_path, selection_path, checkpoint, trial_config):
                if not required.is_file():
                    errors.append(f"{task}: missing required artifact {required}")
        if not counts["COMPLETE"]:
            continue
        payload["tasks"][task] = {
            "study_name": study_name,
            "trial_counts": counts,
            "best_trial": study.best_trial.number,
            "best_validation_mae": study.best_value,
            "best_params": study.best_params,
            "best_checkpoint": str(checkpoint),
            "best_checkpoint_sha256": sha256(checkpoint) if checkpoint.is_file() else None,
            "best_trial_config": str(trial_config),
            "best_trial_config_sha256": sha256(trial_config) if trial_config.is_file() else None,
            "database": str(database),
            "database_sha256": sha256(database),
            "study_status": str(status_path),
            "study_status_sha256": sha256(status_path) if status_path.is_file() else None,
            "endpoint_selection_manifest": str(selection_path),
            "endpoint_selection_manifest_sha256": (
                sha256(selection_path) if selection_path.is_file() else None
            ),
            "search_space": search_space(task, args.protocol),
        }
    if errors:
        raise RuntimeError("Tuning readiness failed:\n- " + "\n- ".join(errors))
    args.output.resolve().parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.resolve().with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output.resolve())
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
