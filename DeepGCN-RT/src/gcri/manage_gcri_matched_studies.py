#!/usr/bin/env python
"""Initialize and safely inspect/recover DeepGCN-STL matched studies."""

import argparse
from pathlib import Path

import optuna

from gcri_data import TASKS
from tune_gcri_optuna import MATCHED_REFERENCE


STUDY_TEMPLATE = "DeepGCN_STL_MATCHED_{task}_V1"
DISPLAY_TASKS = ("NP-KV", "SP-KV", "MP-KV", "P-KV", "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN")
assert set(DISPLAY_TASKS) == set(TASKS)


def storage(root: Path, task: str) -> str:
    return f"sqlite:///{(root.resolve() / task / 'study.sqlite3')}"


def study_name(task: str, template: str = STUDY_TEMPLATE) -> str:
    return template.format(task=task)


def load(root: Path, task: str, template: str = STUDY_TEMPLATE):
    return optuna.load_study(study_name=study_name(task, template), storage=storage(root, task))


def initialize(root: Path, template: str = STUDY_TEMPLATE) -> None:
    for task in DISPLAY_TASKS:
        (root / task).mkdir(parents=True, exist_ok=True)
        study = optuna.create_study(
            study_name=study_name(task, template), storage=storage(root, task),
            direction="minimize", load_if_exists=True,
        )
        reference_present = any(
            trial.state != optuna.trial.TrialState.FAIL
            and (
                trial.params == MATCHED_REFERENCE
                or trial.system_attrs.get("fixed_params") == MATCHED_REFERENCE
            )
            for trial in study.trials
        )
        if not reference_present:
            study.enqueue_trial(MATCHED_REFERENCE)
        print(task, {state.name: sum(t.state == state for t in study.trials)
                     for state in optuna.trial.TrialState})


def repair(root: Path, task: str, include_waiting: bool, retry: bool,
           template: str = STUDY_TEMPLATE) -> None:
    study = load(root, task, template)
    repaired = []
    for trial in study.get_trials(deepcopy=False):
        allowed = {optuna.trial.TrialState.RUNNING}
        if include_waiting:
            allowed.add(optuna.trial.TrialState.WAITING)
        if trial.state not in allowed:
            continue
        params = dict(trial.params or trial.system_attrs.get("fixed_params", {}))
        resume_checkpoint = trial.user_attrs.get("resume_checkpoint")
        study._storage.set_trial_user_attr(
            trial._trial_id, "interruption_recovery", "matched_stl_serial_recovery"
        )
        if trial.state == optuna.trial.TrialState.WAITING:
            study._storage.set_trial_state_values(
                trial._trial_id, optuna.trial.TrialState.FAIL
            )
        else:
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)
        if params and retry:
            attrs = {"retry_of_trial": trial.number}
            if resume_checkpoint and Path(resume_checkpoint).is_file():
                attrs["resume_checkpoint"] = resume_checkpoint
            study.enqueue_trial(params, user_attrs=attrs)
        repaired.append(trial.number)
    if retry:
        trials = study.get_trials(deepcopy=False)
        retried_parents = {
            trial.user_attrs.get("retry_of_trial") for trial in trials
            if trial.user_attrs.get("retry_of_trial") is not None
        }
        active = any(trial.state in {
            optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.WAITING
        } for trial in trials)
        if not active:
            for failed in reversed(trials):
                checkpoint = failed.user_attrs.get("resume_checkpoint")
                if (failed.state == optuna.trial.TrialState.FAIL
                        and failed.number not in retried_parents
                        and checkpoint and Path(checkpoint).is_file()
                        and failed.params):
                    study.enqueue_trial(
                        failed.params,
                        user_attrs={
                            "retry_of_trial": failed.number,
                            "resume_checkpoint": checkpoint,
                        },
                    )
                    break
    print({"task": task, "repaired_as_fail": repaired})


def remaining(root: Path, task: str, target: int,
              template: str = STUDY_TEMPLATE) -> None:
    study = load(root, task, template)
    complete = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    print(max(0, target - complete))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("initialize", "repair", "remaining"))
    parser.add_argument("--root", type=Path, default=Path("outputs/stl_matched/tuning"))
    parser.add_argument("--study-template", default=STUDY_TEMPLATE)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--target", type=int, default=30)
    parser.add_argument("--include-waiting", action="store_true")
    parser.add_argument("--no-retry", action="store_true")
    args = parser.parse_args()
    if "noprune_v2" in str(args.root) and not args.study_template.endswith("_NOPRUNE_V2"):
        raise ValueError("No-pruning V2 root requires an isolated NOPRUNE_V2 study template")
    if args.target != 30:
        raise ValueError("Project default requires 30 completed trials")
    if args.action == "initialize":
        initialize(args.root, args.study_template)
    elif args.task is None:
        parser.error("--task is required for repair and remaining")
    elif args.action == "repair":
        repair(args.root, args.task, args.include_waiting, not args.no_retry,
               args.study_template)
    else:
        remaining(args.root, args.task, args.target, args.study_template)


if __name__ == "__main__":
    main()
