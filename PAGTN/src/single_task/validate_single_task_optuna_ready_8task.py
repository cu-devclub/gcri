#!/usr/bin/env python
"""Gate real STL training on finalized controlled Optuna studies."""

import argparse
import hashlib
import json
from pathlib import Path

import optuna


TASK_ORDER = ("SP-KV", "NP-KV", "P-KV", "SP-VAN", "NP-VAN", "P-VAN", "MP-KV", "MP-VAN")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-complete", type=int, default=34)
    parser.add_argument("--output", default="outputs/stl8_optuna_finalized_manifest.json")
    args = parser.parse_args()
    studies = {}
    errors = []
    for task in TASK_ORDER:
        safe = task.replace("-", "_")
        db_path = Path(f"optuna_single_task_8task_controlled_{safe}.db")
        study_name = f"ST_HP_8TASK_CONTROLLED_{safe}_V1"
        if not db_path.is_file():
            errors.append(f"{task}: missing {db_path}")
            continue
        study = optuna.load_study(study_name=study_name, storage=f"sqlite:///{db_path}")
        counts = {
            state.name: sum(trial.state == state for trial in study.trials)
            for state in optuna.trial.TrialState
        }
        if counts["COMPLETE"] < args.target_complete:
            errors.append(f"{task}: {counts['COMPLETE']}/{args.target_complete} complete")
        if counts["RUNNING"] or counts["WAITING"]:
            errors.append(
                f"{task}: nonterminal trials RUNNING={counts['RUNNING']} WAITING={counts['WAITING']}"
            )
        studies[task] = {
            "study_name": study_name,
            "database": str(db_path),
            "database_sha256": sha256_file(db_path),
            "states": counts,
            "best_trial": study.best_trial.number,
            "best_value": study.best_value,
            "best_params": study.best_params,
            "best_optuna_checkpoint": study.best_trial.user_attrs.get("best_checkpoint"),
        }
    if errors:
        raise RuntimeError("STL Optuna readiness failed:\n- " + "\n- ".join(errors))
    payload = {
        "protocol": "ST_HP_8TASK_CONTROLLED per-endpoint studies",
        "target_complete_trials_per_endpoint": args.target_complete,
        "task_order": list(TASK_ORDER),
        "studies": studies,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))
    print("READY:", output)


if __name__ == "__main__":
    main()
