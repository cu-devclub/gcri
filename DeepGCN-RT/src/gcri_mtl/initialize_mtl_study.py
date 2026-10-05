#!/usr/bin/env python
"""Initialize the shared study and enqueue the reference before parallel workers."""

import argparse

import optuna

from tune_mtl_optuna import REFERENCES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=tuple(REFERENCES), default="broad")
    parser.add_argument("--study-name", default="DeepGCN_RT_MTL8_CONTROLLED_V1")
    parser.add_argument("--storage", default="sqlite:///outputs/mtl/tuning/study.sqlite3")
    args = parser.parse_args()
    reference = REFERENCES[args.protocol]
    storage = optuna.storages.RDBStorage(
        url=args.storage, engine_kwargs={"connect_args": {"timeout": 60}},
        heartbeat_interval=60, grace_period=600,
    )
    study = optuna.create_study(
        study_name=args.study_name, storage=storage, direction="minimize",
        load_if_exists=True,
    )
    active_reference = any(
        trial.state != optuna.trial.TrialState.FAIL
        and (
            trial.params == reference
            or trial.system_attrs.get("fixed_params") == reference
        )
        for trial in study.trials
    )
    if not active_reference:
        study.enqueue_trial(reference)
        print(f"Enqueued the DeepGCN-RT multitask {args.protocol} reference configuration")
    else:
        print("Reference configuration already queued or completed")


if __name__ == "__main__":
    main()
