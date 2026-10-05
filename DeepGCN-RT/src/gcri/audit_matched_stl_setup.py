#!/usr/bin/env python
"""Read-only parity audit for DeepGCN-STL matched versus DeepGCN-MTL matched."""

import argparse
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import optuna

from gcri_data import TASKS, sha256
from manage_gcri_matched_studies import DISPLAY_TASKS, STUDY_TEMPLATE
from tune_gcri_optuna import MATCHED_REFERENCE, search_space


def load_mtl_tuner(path: Path):
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("matched_mtl_tuner_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=("pagtn-matched", "pagtn-matched-noprune"),
                        default="pagtn-matched")
    parser.add_argument("--root", type=Path, default=Path("outputs/stl_matched/tuning"))
    parser.add_argument("--study-template", default=STUDY_TEMPLATE)
    parser.add_argument("--mtl-study")
    parser.add_argument("--mtl-database", type=Path)
    args = parser.parse_args()
    if args.protocol == "pagtn-matched-noprune" and not (
        "noprune_v2" in str(args.root)
        and args.study_template.endswith("_NOPRUNE_V2")
        and args.mtl_study and args.mtl_study.endswith("_NOPRUNE_V2")
        and args.mtl_database and "noprune_v2" in str(args.mtl_database)
    ):
        raise ValueError("V2 audit requires isolated STL and MTL study identities")
    project = Path.cwd()
    pagtn = (project / "../PAGTN").resolve()
    tuning_root = project / args.root
    mtl_tuner_path = project / "src/gcri_mtl/tune_mtl_optuna.py"
    mtl = load_mtl_tuner(mtl_tuner_path)

    stl_space = search_space("NP-KV", args.protocol)
    mtl_common_space = dict(mtl.PAGTN_MATCHED_SEARCH_SPACE)
    task_weight_space = mtl_common_space.pop("task_weight_scheme")
    stl_source = (project / "src/gcri/tune_gcri_optuna.py").read_text()
    mtl_source = mtl_tuner_path.read_text()
    common_checks = {
        "common_search_spaces_identical": stl_space == mtl_common_space,
        "common_reference_params_identical": (
            MATCHED_REFERENCE
            == {key: value for key, value in mtl.PAGTN_MATCHED_REFERENCE.items()
                if key != "task_weight_scheme"}
        ),
        "mtl_only_extra_factor_is_task_weighting": task_weight_space == ["equal", "balanced"],
        "both_use_smooth_l1": (
            "nn.SmoothL1Loss" in stl_source
            and "masked_weighted_smooth_l1" in mtl_source
        ),
        "both_use_cosine_t0_200": (
            "CosineAnnealingWarmRestarts" in stl_source
            and "T_0=200" in stl_source
            and "CosineAnnealingWarmRestarts" in mtl_source
            and "T_0=200" in mtl_source
        ),
        "both_use_adam": "torch.optim.Adam" in stl_source and "torch.optim.Adam" in mtl_source,
        "stl_has_20_tpe_startup_trials": (
            'n_startup_trials=20 if args.protocol in {"pagtn-matched", "pagtn-matched-noprune"} else 10'
            in stl_source
        ),
        "stl_pruner_matches_requested_protocol": (
            "optuna.pruners.NopPruner()" in stl_source
            and "optuna.pruners.NopPruner()" in mtl_source
            and 'if args.protocol == "pagtn-matched"' in stl_source
            and 'if args.protocol == "pagtn-matched"' in mtl_source
        ) if args.protocol == "pagtn-matched-noprune" else all(
            marker in stl_source for marker in (
                "n_startup_trials=5", "n_warmup_steps=25", "interval_steps=5"
            )
        ),
        "task_sets_identical": set(DISPLAY_TASKS) == set(TASKS),
    }

    mtl_split_path = pagtn / "data/splits/optuna_8task_full_80_20_seed72.json"
    mtl_split = json.loads(mtl_split_path.read_text())
    mtl_fold = mtl_split["folds"][0]
    mtl_train = set(map(int, mtl_fold["train_row_ids"]))
    mtl_valid = set(map(int, mtl_fold["val_row_ids"]))
    task_audits = {}
    for task in DISPLAY_TASKS:
        database = tuning_root / task / "study.sqlite3"
        study = optuna.load_study(
            study_name=args.study_template.format(task=task),
            storage=f"sqlite:///{database.resolve()}",
        )
        states = Counter(trial.state.name for trial in study.trials)
        waiting = [trial for trial in study.trials
                   if trial.state == optuna.trial.TrialState.WAITING]
        split_path = pagtn / f"data/splits/single_tasks_8task_optuna/{task}_optuna_80_20_seed72.json"
        split = json.loads(split_path.read_text())
        fold = split["folds"][0]
        task_checks = {
            "clean_initialized_study": (
                states.get("WAITING", 0) == 1
                and states.get("RUNNING", 0) == 0
                and states.get("COMPLETE", 0) == 0
                and states.get("FAIL", 0) == 0
            ),
            "queued_reference_matches": (
                len(waiting) == 1
                and waiting[0].system_attrs.get("fixed_params") == MATCHED_REFERENCE
            ),
            "stl_split_derived_from_mtl_hash": (
                split["source_mtl_split_sha256"] == sha256(mtl_split_path)
            ),
            "training_molecules_match_mtl_partition": (
                set(map(int, fold["train_combined_row_ids"])).issubset(mtl_train)
                and not set(map(int, fold["train_combined_row_ids"])) & mtl_valid
            ),
            "validation_molecules_match_mtl_partition": (
                set(map(int, fold["val_combined_row_ids"])).issubset(mtl_valid)
                and not set(map(int, fold["val_combined_row_ids"])) & mtl_train
            ),
        }
        task_audits[task] = {"states": dict(states), "checks": task_checks}

    if args.mtl_study and args.mtl_database:
        mtl_study = optuna.load_study(
            study_name=args.mtl_study,
            storage=f"sqlite:///{args.mtl_database.resolve()}",
        )
        mtl_states = Counter(trial.state.name for trial in mtl_study.trials)
        mtl_waiting = [trial for trial in mtl_study.trials
                       if trial.state == optuna.trial.TrialState.WAITING]
        common_checks["mtl_clean_reference_study"] = (
            mtl_states == {"WAITING": 1}
            and len(mtl_waiting) == 1
            and mtl_waiting[0].system_attrs.get("fixed_params") == mtl.PAGTN_MATCHED_REFERENCE
        )
    passed = all(common_checks.values()) and all(
        all(item["checks"].values()) for item in task_audits.values()
    )
    payload = {
        "status": "PASS" if passed else "FAIL",
        "comparison": "DeepGCN-STL matched versus DeepGCN-MTL matched",
        "protocol": args.protocol,
        "pruner": "NopPruner" if args.protocol == "pagtn-matched-noprune" else "MedianPruner",
        "stl_search_space": stl_space,
        "mtl_additional_factor": {"task_weight_scheme": task_weight_space},
        "fixed_training": {
            "optimizer": "Adam",
            "loss": "SmoothL1 (masked and task-weighted for MTL)",
            "scheduler": "CosineAnnealingWarmRestarts(T_0=200)",
            "max_epochs": 200,
            "min_epochs": 50,
            "patience": 30,
            "seed": 72,
        },
        "common_checks": common_checks,
        "tasks": task_audits,
    }
    print(json.dumps(payload, indent=2))
    if not passed:
        raise RuntimeError("Matched STL setup audit failed")


if __name__ == "__main__":
    main()
