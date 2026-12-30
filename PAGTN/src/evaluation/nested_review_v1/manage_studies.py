#!/usr/bin/env python
"""Create, audit, repair, and freeze isolated nested candidate studies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import optuna

from protocol import (
    INTERNAL_TASK_ORDER,
    TARGET_COMPLETE,
    load_candidates,
    parameters,
    sha256,
    study_name,
)


def counts(study: optuna.Study) -> dict[str, int]:
    return {
        state.name: sum(trial.state == state for trial in study.trials)
        for state in optuna.trial.TrialState
    }


def storage_url(path: Path) -> str:
    return "sqlite:///" + str(path.resolve())


def candidate_identity(trial: optuna.trial.FrozenTrial) -> int | None:
    value = trial.user_attrs.get("candidate_id")
    return int(value) if value is not None else None


def initialize_one(
    *, root: Path, candidates_path: Path, backbone: str, mode: str,
    fold: int, task: str | None,
) -> dict:
    payload = load_candidates(candidates_path)
    key = backbone.lower()
    name = study_name(backbone, mode, fold, task)
    relative = Path(backbone.lower()) / mode.lower() / f"fold_{fold}"
    if task:
        relative /= task
    directory = root.resolve() / relative
    directory.mkdir(parents=True, exist_ok=True)
    database = directory / "study.sqlite3"
    study = optuna.create_study(
        study_name=name,
        storage=storage_url(database),
        direction="minimize",
        sampler=optuna.samplers.RandomSampler(seed=72),
        pruner=optuna.pruners.NopPruner(),
        load_if_exists=True,
    )
    if study.trials:
        raise RuntimeError(f"Refusing to initialize nonempty study {name}")
    candidate_hash = sha256(candidates_path)
    for candidate in payload[key]:
        study.enqueue_trial(
            parameters(candidate, mode.lower()),
            user_attrs={
                "candidate_id": candidate["candidate_id"],
                "candidate_file_sha256": candidate_hash,
                "protocol": "nested_10configuration_v1",
            },
        )
    result = status_payload(
        study=study, database=database, candidates_path=candidates_path,
        backbone=backbone, mode=mode, fold=fold, task=task,
    )
    (directory / "study_status.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def status_payload(
    *, study: optuna.Study, database: Path, candidates_path: Path,
    backbone: str, mode: str, fold: int, task: str | None,
) -> dict:
    state_counts = counts(study)
    by_candidate: dict[int, list[str]] = {index: [] for index in range(TARGET_COMPLETE)}
    for trial in study.trials:
        identity = candidate_identity(trial)
        if identity is None or identity not in by_candidate:
            raise RuntimeError(f"Trial {trial.number} has no valid candidate identity")
        by_candidate[identity].append(trial.state.name)
    return {
        "study_name": study.study_name,
        "backbone": backbone,
        "mode": mode,
        "task": task,
        "fold": fold,
        "database": str(database.resolve()),
        "candidate_file": str(candidates_path.resolve()),
        "candidate_file_sha256": sha256(candidates_path),
        "target_complete": TARGET_COMPLETE,
        "trial_counts": state_counts,
        "states_by_candidate": by_candidate,
        "ready_to_freeze": (
            state_counts["COMPLETE"] == TARGET_COMPLETE
            and state_counts["RUNNING"] == 0
            and state_counts["WAITING"] == 0
            and all(states.count("COMPLETE") == 1 for states in by_candidate.values())
        ),
    }


def repair_one(
    *, database: Path, candidates_path: Path, backbone: str,
    mode: str, fold: int, task: str | None,
) -> dict:
    payload = load_candidates(candidates_path)
    study = optuna.load_study(
        study_name=study_name(backbone, mode, fold, task),
        storage=storage_url(database),
    )
    state_counts = counts(study)
    if state_counts["RUNNING"]:
        raise RuntimeError("A RUNNING trial must be audited before repair")
    candidate_hash = sha256(candidates_path)
    for candidate in payload[backbone.lower()]:
        identity = candidate["candidate_id"]
        trials = [trial for trial in study.trials if candidate_identity(trial) == identity]
        if any(trial.state in {
            optuna.trial.TrialState.COMPLETE,
            optuna.trial.TrialState.WAITING,
            optuna.trial.TrialState.RUNNING,
        } for trial in trials):
            continue
        failed = [trial for trial in trials if trial.state == optuna.trial.TrialState.FAIL]
        resume_checkpoint = None
        if failed:
            previous = max(failed, key=lambda trial: trial.number)
            resume_checkpoint = previous.user_attrs.get("resume_checkpoint")
            if not resume_checkpoint:
                suffix = "last.ckpt" if backbone == "PAGTN" else "last_state.pth"
                inferred = database.parent / "checkpoints" / f"trial_{previous.number}" / suffix
                if inferred.is_file():
                    resume_checkpoint = str(inferred.resolve())
        user_attrs = {
            "candidate_id": identity,
            "candidate_file_sha256": candidate_hash,
            "protocol": "nested_10configuration_v1",
            "repair_retry": len(trials),
        }
        if resume_checkpoint:
            user_attrs["resume_checkpoint"] = resume_checkpoint
        study.enqueue_trial(
            parameters(candidate, mode.lower()),
            user_attrs=user_attrs,
        )
    return status_payload(
        study=study, database=database, candidates_path=candidates_path,
        backbone=backbone, mode=mode, fold=fold, task=task,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("initialize", "status", "repair", "finalize"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--backbone", choices=("PAGTN", "DEEPGCN"), required=True)
    parser.add_argument("--mode", choices=("MTL", "STL"), required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--task", choices=INTERNAL_TASK_ORDER)
    args = parser.parse_args()
    name = study_name(args.backbone, args.mode, args.fold, args.task)
    relative = Path(args.backbone.lower()) / args.mode.lower() / f"fold_{args.fold}"
    if args.task:
        relative /= args.task
    directory = args.root.resolve() / relative
    database = directory / "study.sqlite3"
    if args.action == "initialize":
        result = initialize_one(
            root=args.root, candidates_path=args.candidates.resolve(),
            backbone=args.backbone, mode=args.mode, fold=args.fold, task=args.task,
        )
    else:
        if not database.is_file():
            raise FileNotFoundError(database)
        if args.action == "repair":
            result = repair_one(
                database=database, candidates_path=args.candidates.resolve(),
                backbone=args.backbone, mode=args.mode, fold=args.fold, task=args.task,
            )
        else:
            study = optuna.load_study(study_name=name, storage=storage_url(database))
            result = status_payload(
                study=study, database=database,
                candidates_path=args.candidates.resolve(), backbone=args.backbone,
                mode=args.mode, fold=args.fold, task=args.task,
            )
            if args.action == "finalize" and not result["ready_to_freeze"]:
                raise RuntimeError("Study is not ready to freeze")
            if args.action == "finalize":
                best = study.best_trial
                result["best_trial"] = best.number
                result["best_candidate_id"] = candidate_identity(best)
                result["best_value"] = best.value
                result["best_params"] = best.params
                (directory / "selection_manifest.json").write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
        (directory / "study_status.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

