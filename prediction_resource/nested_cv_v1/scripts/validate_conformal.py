#!/usr/bin/env python3
"""Validate foldwise split-conformal intervals on nested PAGTN–MTL predictions."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ENDPOINTS = {
    "NP-K": "NP-KV",
    "SNP-K": "SP-KV",
    "MP-K": "MP-KV",
    "P-K": "P-KV",
    "NP-VDK": "NP-VAN",
    "SNP-VDK": "SP-VAN",
    "MP-VDK": "MP-VAN",
    "P-VDK": "P-VAN",
}
SEED = 72
MIN_LABELS = 30
NOMINAL_COVERAGE = 0.90
PREDICTIONS = "primary_pagtn_all_endpoint_predictions.csv"
SPLIT = "mtl8_outer_test_k5_seed72.json"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read_inputs(inputs, receipt):
    predictions_path, split_path = inputs / PREDICTIONS, inputs / SPLIT
    hashes = {path.name: sha256(path) for path in (predictions_path, split_path, receipt)}
    report = read_json(receipt)
    if (
        report["status"] != "PASS"
        or report["branch"] != "nested"
        or hashes[PREDICTIONS] != report["artifact_sha256"][PREDICTIONS]
        or hashes[SPLIT] != report["split_sha256"]
    ):
        raise ValueError("Input files must match the validated nested experiment receipt.")
    split = read_json(split_path)
    if split["dataset_sha256"] != report["dataset_sha256"] or split["n_splits"] != 5:
        raise ValueError("Unexpected split provenance or fold count.")
    with predictions_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {int(row["row_id"]): row for row in rows}
    if (
        len(rows) != split["total_rows"] or set(by_id) != set(range(len(rows)))
        or len({row["inchi"] for row in rows}) != len(rows)
        or any(not row["inchi"] for row in rows)
    ):
        raise ValueError("Expected one unique standardized molecular identity per data row.")
    return by_id, split["folds"], hashes


def calibration_split(rows, folds):
    assignments = []
    calibration = {}
    evaluation = {}
    outer_union = set()
    for expected_fold, record in enumerate(sorted(folds, key=lambda item: item["fold"])):
        fold = record["fold"]
        test = set(record["outer_test_row_ids"])
        train = set(record["inner_train_row_ids"])
        validation = set(record["inner_val_row_ids"])
        if (
            fold != expected_fold or test & (train | validation | outer_union)
            or train & validation or test | train | validation != set(rows)
        ):
            raise ValueError(f"Outer-test identities overlap another partition for fold {fold}.")
        outer_union.update(test)
        keys = {row_id: hashlib.sha256(f"{SEED}\0{fold}\0{rows[row_id]['inchi']}".encode()).hexdigest()
                for row_id in test}
        ordered = sorted(test, key=lambda row_id: (keys[row_id], row_id))
        midpoint = len(ordered) // 2
        calibration[fold] = ordered[:midpoint]
        evaluation[fold] = ordered[midpoint:]
        for partition, members in (("calibration", calibration[fold]), ("evaluation", evaluation[fold])):
            assignments.extend({
                "row_id": row_id, "fold": fold, "partition": partition, "ordering_sha256": keys[row_id],
            } for row_id in members)
    if outer_union != set(rows):
        raise ValueError("Outer-test folds must cover all molecular identities exactly once.")
    return calibration, evaluation, assignments


def analyze(rows, folds, calibration, evaluation):
    for row in rows.values():
        for endpoint in ENDPOINTS:
            observed = row[endpoint + "_observed"]
            measured = row[endpoint + "_experimental"]
            predicted = float(row[endpoint + "_predicted"])
            if (
                observed not in {"0", "1"} or bool(measured) != (observed == "1")
                or not math.isfinite(predicted) or (bool(measured) and not math.isfinite(float(measured)))
            ):
                raise ValueError(f"Invalid prediction or observation for {row['row_id']} at {endpoint}.")

    summaries = []
    fold_thresholds = []
    checked_intervals = []
    for endpoint, task in ENDPOINTS.items():
        counts = []
        for record in sorted(folds, key=lambda item: item["fold"]):
            fold = record["fold"]
            labeled_cal = [row_id for row_id in calibration[fold] if rows[row_id][endpoint + "_observed"] == "1"]
            labeled_eval = [row_id for row_id in evaluation[fold] if rows[row_id][endpoint + "_observed"] == "1"]
            if len(labeled_cal) + len(labeled_eval) != record["outer_test_label_counts"][task]:
                raise ValueError(f"Label count differs from the split manifest for {endpoint}, fold {fold}.")
            counts.append((fold, labeled_cal, labeled_eval))
        minimum_cal = min(len(cal) for _, cal, _ in counts)
        minimum_eval = min(len(ev) for _, _, ev in counts)
        supported = min(minimum_cal, minimum_eval) >= MIN_LABELS
        cal_n = sum(len(cal) for _, cal, _ in counts)
        eval_n = sum(len(ev) for _, _, ev in counts)
        withheld_reason = "" if supported else "Fewer than 30 observed calibration or evaluation labels in an outer fold"
        covered = 0
        widths = []
        for fold, cal, ev in counts:
            rank = half_width = fold_covered = None
            if supported:
                # Integer arithmetic implements ceil(0.90 * (n + 1)) exactly.
                rank = (9 * (len(cal) + 1) + 9) // 10
                residuals = sorted(
                    abs(float(rows[i][endpoint + "_experimental"]) - float(rows[i][endpoint + "_predicted"]))
                    for i in cal
                )
                half_width = residuals[rank - 1]
                fold_covered = 0
                for row_id in ev:
                    row = rows[row_id]
                    measured = float(row[endpoint + "_experimental"])
                    predicted = float(row[endpoint + "_predicted"])
                    absolute_error = abs(measured - predicted)
                    contains = int(absolute_error <= half_width)
                    fold_covered += contains
                    checked_intervals.append({
                        "row_id": row_id, "endpoint": endpoint, "fold": fold, "observed_RI": measured,
                        "predicted_RI": predicted, "absolute_error_RI": absolute_error,
                        "lower_RI": predicted - half_width, "upper_RI": predicted + half_width, "covered": contains,
                    })
                covered += fold_covered
                widths.extend([2 * half_width] * len(ev))
            fold_thresholds.append({
                "endpoint": endpoint, "fold": fold, "interval_status": "eligible" if supported else "withheld",
                "calibration_n": len(cal), "evaluation_n": len(ev), "calibration_rank_1_based": rank,
                "half_width_RI": half_width, "full_width_RI": None if half_width is None else 2 * half_width,
                "evaluation_covered_n": fold_covered,
                "evaluation_coverage": None if fold_covered is None else fold_covered / len(ev),
                "withheld_reason": withheld_reason,
            })
        summaries.append({
            "endpoint": endpoint,
            "interval_status": "eligible" if supported else "withheld",
            "observed_n": cal_n + eval_n,
            "calibration_n": cal_n,
            "evaluation_n": eval_n,
            "minimum_calibration_n_per_fold": minimum_cal,
            "minimum_evaluation_n_per_fold": minimum_eval,
            "nominal_coverage": NOMINAL_COVERAGE if supported else None,
            "evaluation_covered_n": covered if supported else None,
            "evaluation_coverage": covered / eval_n if supported else None,
            "median_full_width_RI": statistics.median(widths) if supported else None,
            "mean_full_width_RI": statistics.mean(widths) if supported else None,
            "minimum_full_width_RI": min(widths) if supported else None,
            "maximum_full_width_RI": max(widths) if supported else None,
            "unmeasured_prediction_n": len(rows) - cal_n - eval_n,
            "unmeasured_prediction_n_with_thresholds": len(rows) - cal_n - eval_n if supported else 0,
            "withheld_reason": withheld_reason,
        })
    return summaries, fold_thresholds, checked_intervals


def main():
    here = Path(__file__).resolve().parent
    default_receipt = (
        here.parents[2] / "PAGTN_server_update" / "resubmission_reports_v1" / "verified_nested_20261201"
        / "REPORT_COMPLETE.json"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=here.parent / "inputs")
    parser.add_argument("--receipt", type=Path, default=default_receipt)
    parser.add_argument("--output", type=Path, default=here)
    args = parser.parse_args()
    rows, folds, input_hashes = read_inputs(args.inputs, args.receipt)
    calibration, evaluation, assignments = calibration_split(rows, folds)
    summaries, thresholds, checked = analyze(rows, folds, calibration, evaluation)

    args.output.mkdir(parents=True, exist_ok=True)
    products = {
        "outer_test_calibration_assignment.csv": assignments,
        "fold_endpoint_conformal_thresholds.csv": thresholds,
        "endpoint_conformal_evaluation.csv": summaries,
        "held_out_observed_conformal_intervals.csv": checked,
    }
    for name, content in products.items():
        write_csv(args.output / name, content)

    provenance = {
        "status": "PASS",
        "model": "Nested fold-specific PAGTN-MTL, prediction means across seeds 72, 172 and 272",
        "input_sha256": input_hashes,
        "script_sha256": sha256(Path(__file__)),
        "output_sha256": {name: sha256(args.output / name) for name in products},
        "ordering": "Sort each outer-test fold by SHA-256 of UTF-8 seed, NUL, fold, NUL, standardized InChI. Break ties by row ID. The first floor(n/2) molecules form calibration, the rest form evaluation. Share assignments across endpoints.",
        "assignment_seed": SEED,
        "nominal_coverage": NOMINAL_COVERAGE,
        "minimum_observed_labels_per_fold_per_partition": MIN_LABELS,
        "eligibility_rule": "Require the minimum for both partitions in every fold of an endpoint.",
        "conformal_rank": "ceil(0.90 * (n_calibration + 1)), a one-based rank among calibration absolute residuals within the same fold and endpoint",
        "interval": "Three-seed mean prediction plus or minus the selected absolute residual quantile",
        "summary": "Coverage pools covered counts and observations across disjoint evaluation subsets. Median and mean full widths are evaluation-observation weighted. Minimum and maximum are across the five fold widths.",
        "scope": "Evaluation uses observed labels that were held out of fitting, candidate selection and interval calibration for their fold-specific predictor. The nominal marginal target assumes exchangeability with its calibration scores. Coverage for unmeasured combinations, new chemical domains or particular laboratory methods is unverified.",
        "eligible_endpoints": [item["endpoint"] for item in summaries if item["interval_status"] == "eligible"],
        "withheld_endpoints": [item["endpoint"] for item in summaries if item["interval_status"] == "withheld"],
        "evaluated_intervals": len(checked),
        "unmeasured_predictions_with_thresholds": sum(item["unmeasured_prediction_n_with_thresholds"] for item in summaries),
    }
    (args.output / "conformal_validation_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8",
    )
    for item in summaries:
        if item["interval_status"] == "withheld":
            print(f"{item['endpoint']}: withheld (cal {item['calibration_n']}, eval {item['evaluation_n']})")
            continue
        print(f"{item['endpoint']}: {item['evaluation_covered_n']}/{item['evaluation_n']} covered "
              f"({item['evaluation_coverage']:.1%}), median full width {item['median_full_width_RI']:.1f} RI")
    print(f"Thresholds available for {provenance['unmeasured_predictions_with_thresholds']:,} unmeasured pairs.")


if __name__ == "__main__":
    main()
