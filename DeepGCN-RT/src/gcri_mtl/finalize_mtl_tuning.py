#!/usr/bin/env python
"""Freeze the DeepGCN-RT-MTL study only after 30 completed, inactive trials."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import optuna

from gcri_mtl import sha256
from tune_mtl_optuna import SEARCH_SPACES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=tuple(SEARCH_SPACES), default="broad")
    parser.add_argument("--study-name", default="DeepGCN_RT_MTL8_CONTROLLED_V1")
    parser.add_argument("--database", type=Path, default=Path("outputs/mtl/tuning/study.sqlite3"))
    parser.add_argument("--output", type=Path, default=Path("outputs/mtl/tuning/finalized_manifest.json"))
    parser.add_argument("--target-complete-trials", type=int, default=30)
    args = parser.parse_args()
    if args.protocol == "pagtn-matched-noprune" and not (
        args.study_name.endswith("_NOPRUNE_V2")
        and "noprune_v2" in str(args.database)
        and "noprune_v2" in str(args.output)
    ):
        raise ValueError("No-pruning finalization requires isolated V2 study and paths")
    study = optuna.load_study(study_name=args.study_name,
                              storage=f"sqlite:///{args.database.resolve()}")
    counts = {state.name: sum(t.state == state for t in study.trials)
              for state in optuna.trial.TrialState}
    errors = []
    if counts["COMPLETE"] < args.target_complete_trials:
        errors.append(f"only {counts['COMPLETE']} COMPLETE trials; need {args.target_complete_trials}")
    if counts["RUNNING"] or counts["WAITING"]:
        errors.append(f"active states remain: {counts}")
    if args.protocol == "pagtn-matched-noprune" and counts["PRUNED"]:
        errors.append(f"no-pruning study contains PRUNED trials: {counts}")
    if counts["COMPLETE"]:
        best = study.best_trial
        checkpoint = Path(best.user_attrs.get("best_checkpoint", ""))
        config = Path(best.user_attrs.get("trial_config", ""))
        for path in (checkpoint, config):
            if not path.is_file():
                errors.append(f"missing best-trial artifact: {path}")
    if errors:
        raise RuntimeError("Tuning is not ready to freeze:\n- " + "\n- ".join(errors))
    payload = {
        "status": "FINALIZED", "model": "DeepGCN-RT-MTL",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_name": args.study_name, "trial_counts": counts,
        "target_complete_trials": args.target_complete_trials,
        "selection_metric": "validation_macro_mae",
        "best_trial": best.number, "best_validation_macro_mae": best.value,
        "best_params": best.params,
        "best_checkpoint": str(checkpoint), "best_checkpoint_sha256": sha256(checkpoint),
        "best_trial_config": str(config), "best_trial_config_sha256": sha256(config),
        "database": str(args.database), "database_sha256": sha256(args.database),
        "protocol": args.protocol, "search_space": SEARCH_SPACES[args.protocol],
        "pruner": "NopPruner" if args.protocol == "pagtn-matched-noprune" else "MedianPruner" if args.protocol == "pagtn-matched" else "NopPruner",
        "upstream_commit": Path("UPSTREAM_COMMIT").read_text().strip(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(args.output)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
