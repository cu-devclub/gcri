#!/usr/bin/env python
"""Export fixed-comparison summaries without changing internal task identifiers.

Only presentation names and ordering change. Endpoint fold means and pooled
endpoint estimates are kept in explicitly different fields. Uses the standard
library so that exporting does not require a training environment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path


TASK_NAMES = {
    "NP-KV": "NP-K", "SP-KV": "SNP-K", "MP-KV": "MP-K", "P-KV": "P-K",
    "NP-VAN": "NP-VDK", "SP-VAN": "SNP-VDK", "MP-VAN": "MP-VDK", "P-VAN": "P-VDK",
}
SCHEMES = ("primary", "morgan_cluster")
SCHEME_NAMES = {"primary": "Primary", "morgan_cluster": "Morgan clusters"}
SCHEME_PARTITIONS = {"primary": "primary partitions", "morgan_cluster": "Morgan-cluster partitions"}
BACKBONES = ("pagtn", "deepgcn")
BACKBONE_NAMES = {"pagtn": "PAGTN", "deepgcn": "DeepGCN--RT"}
MODES = ("stl", "mtl")
SOURCES = (
    "endpoint_summary.csv", "overall_summary.csv",
    "stl_mtl_endpoint_comparison.csv", "training_cost_summary.csv",
)
INITIALIZATION_CAVEAT = (
    "Training random-number generators used seed 72 for one fit per model and outer fold; "
    "PAGTN applied this seed after model construction, leaving its initial "
    "weights uncontrolled. DeepGCN applied the seed before model construction. "
    "No prediction averaging across seeds was performed."
)
RUNTIME_SCOPE = (
    "Recorded final-process training/evaluation runtime only; excludes earlier "
    "allocations for resumed fits and is not total GPU allocation time."
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path, keys: tuple[str, ...], expected: set[tuple[str, ...]]) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not set(keys).issubset(reader.fieldnames):
            raise ValueError(f"Missing identity columns in {path}")
        rows = {}
        for row in reader:
            if None in row or any(value is None or value == "" for value in row.values()):
                raise ValueError(f"Incomplete CSV record in {path}")
            key = tuple(row[name] for name in keys)
            if key in rows:
                raise ValueError(f"Duplicate identity {key} in {path}")
            rows[key] = row
    if set(rows) != expected:
        raise ValueError(f"Unexpected identity coverage in {path}: missing={expected-set(rows)}, extra={set(rows)-expected}")
    return rows


def number(row: dict, name: str, *, nonnegative: bool = True) -> float:
    value = float(row[name])
    if not math.isfinite(value) or (nonnegative and value < 0):
        raise ValueError(f"Invalid numeric field {name}: {row[name]}")
    return value


def integer(row: dict, name: str, expected: int | None = None) -> int:
    value = number(row, name)
    if not value.is_integer() or (expected is not None and value != expected):
        raise ValueError(f"Invalid integer field {name}: {row[name]}")
    return int(value)


def close(actual: float, expected: float, label: str) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-8):
        raise ValueError(f"Inconsistent {label}: {actual} versus {expected}")


def gain(stl: float, mtl: float) -> float:
    if stl <= 0:
        raise ValueError("STL MAE must be positive to calculate a percentage gain")
    return 100 * (stl - mtl) / stl


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def latex_mean(mean: float, sd: float) -> str:
    return rf"${mean:.2f}\pm{sd:.2f}$"


def endpoint_table(rows: list[dict], scheme: str) -> str:
    by_key = {(row["scheme"], row["backbone"], row["endpoint"]): row for row in rows}
    lines = [
        r"\begin{table*}[!t]",
        rf"\caption{{Endpoint MAE on {SCHEME_PARTITIONS[scheme]} in the fixed-configuration sensitivity analysis: one fit per model and outer fold, with no averaging across seeds.}}",
        rf"\label{{tbl:fixed_endpoint_{scheme}}}",
        r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{7pt}",
        r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
        r"& \multicolumn{2}{c}{PAGTN} & \multicolumn{2}{c}{DeepGCN--RT} \\",
        r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
        r"Endpoint & STL & MTL & STL & MTL \\", r"\midrule",
    ]
    for endpoint in TASK_NAMES.values():
        cells = [endpoint]
        for backbone in BACKBONES:
            row = by_key[scheme, backbone, endpoint]
            cells.extend(latex_mean(row[f"{mode}_fold_mean_mae"], row[f"{mode}_fold_sd_mae"]) for mode in MODES)
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}", r"\vspace{1mm}",
        r"\parbox{0.96\textwidth}{\scriptsize\raggedright",
        r"\emph{Note:} Values are mean $\pm$ sample SD of five outer-fold MAEs in RI units. "
        r"NP, SNP, MP, and P denote nonpolar, semi-nonpolar, Midpolar, and polar phases; "
        r"K and VDK denote the Kov\'ats and Van den Dool and Kratz indices. "
        r"The training random-number generators were seeded with 72. For PAGTN this occurred after model construction, "
        r"leaving initial weights uncontrolled; DeepGCN--RT was seeded before construction. "
        r"This analysis does not quantify variability across initializations.}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def overall_table(rows: list[dict]) -> str:
    lines = [
        r"\begin{table*}[!t]",
        r"\caption{Aggregate MAE in the fixed-configuration sensitivity analysis: one fit per model and outer fold, with no averaging across seeds.}",
        r"\label{tbl:fixed_overall}", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{7pt}", r"\begin{tabular}{@{}lllrrr@{}}", r"\toprule",
        r"Partition & Backbone & Model & Eight-endpoint macro-MAE & Six-endpoint macro-MAE & Pooled micro-MAE \\",
        r"\midrule",
    ]
    for index, row in enumerate(rows):
        if index and row["scheme"] != rows[index - 1]["scheme"]:
            lines.append(r"\midrule")
        for mode in MODES:
            cells = [SCHEME_NAMES[row["scheme"]], BACKBONE_NAMES[row["backbone"]], mode.upper()]
            cells.extend(latex_mean(row[f"{mode}_{metric}_mean"], row[f"{mode}_{metric}_sd"]) for metric in ("macro", "six_macro"))
            cells.append(f'{row[f"{mode}_micro_mae"]:.2f}')
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}", r"\vspace{1mm}",
        r"\parbox{0.96\textwidth}{\scriptsize\raggedright",
        r"\emph{Note:} Macro-MAE gives equal weight to the endpoint MAEs within each fold; "
        r"values are mean $\pm$ sample SD across five folds. The six-endpoint summary "
        r"excludes MP-K and MP-VDK. Micro-MAE pools all observed out-of-fold "
        r"compound--endpoint absolute errors. All values are in RI units. "
        r"The training random-number generators were seeded with 72, after model construction for PAGTN "
        r"(initial weights uncontrolled) and before construction for DeepGCN--RT.}",
        r"\end{table*}",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    source, output = args.results_dir.resolve(), args.output_dir.resolve()
    endpoint_keys = set(itertools.product(SCHEMES, BACKBONES, MODES, TASK_NAMES))
    pair_keys = set(itertools.product(SCHEMES, BACKBONES, TASK_NAMES))
    overall_keys = set(itertools.product(SCHEMES, BACKBONES, MODES))
    endpoints = read_rows(source / SOURCES[0], ("scheme", "backbone", "mode", "task"), endpoint_keys)
    overall = read_rows(source / SOURCES[1], ("scheme", "backbone", "mode"), overall_keys)
    comparisons = read_rows(source / SOURCES[2], ("scheme", "backbone", "task"), pair_keys)
    costs = read_rows(source / SOURCES[3], ("scheme", "backbone", "mode"), overall_keys)
    endpoint_rows, overall_rows, cost_rows = [], [], []

    for scheme, backbone in itertools.product(SCHEMES, BACKBONES):
        summary = {"scheme": scheme, "backbone": backbone}
        for mode in MODES:
            record = overall[scheme, backbone, mode]
            for field in ("macro_mean", "macro_sd", "six_macro_mean", "six_macro_sd", "micro_mae"):
                summary[f"{mode}_{field}"] = number(record, field)
            summary[f"{mode}_observations"] = integer(record, "observations")
            if summary[f"{mode}_observations"] <= 0:
                raise ValueError("Observation count must be positive")
            cost = costs[scheme, backbone, mode]
            integer(cost, "runs", 40 if mode == "stl" else 5)
            cost_row = {"scheme": scheme, "backbone": backbone, "mode": mode}
            for name in cost:
                if name not in cost_row:
                    display_name = {
                        "total_gpu_hours": "recorded_runtime_hours",
                        "mean_runtime_seconds": "mean_recorded_runtime_seconds",
                    }.get(name, name)
                    cost_row[display_name] = number(cost, name)
            cost_row["runtime_scope"] = RUNTIME_SCOPE
            cost_rows.append(cost_row)
        if summary["stl_observations"] != summary["mtl_observations"]:
            raise ValueError("STL/MTL observation counts differ")
        for metric, field in (("macro", "macro_mean"), ("six_macro", "six_macro_mean"), ("micro", "micro_mae")):
            summary[f"{metric}_delta_stl_minus_mtl"] = summary[f"stl_{field}"] - summary[f"mtl_{field}"]
            summary[f"{metric}_mtl_gain_percent"] = gain(summary[f"stl_{field}"], summary[f"mtl_{field}"])
        summary["folds"] = 5
        summary["fits_per_model_fold"] = 1
        summary["prediction_seed_averaging"] = False
        overall_rows.append(summary)

        for task, display in TASK_NAMES.items():
            row = {"scheme": scheme, "backbone": backbone, "endpoint": display, "internal_task": task}
            for mode in MODES:
                record = endpoints[scheme, backbone, mode, task]
                integer(record, "folds", 5)
                for field in ("fold_mean_mae", "fold_sd_mae"):
                    row[f"{mode}_{field}"] = number(record, field)
                row[f"{mode}_mean_plus_minus_sample_sd"] = f'{row[f"{mode}_fold_mean_mae"]:.2f} ± {row[f"{mode}_fold_sd_mae"]:.2f}'
            row["fold_mean_delta_stl_minus_mtl"] = row["stl_fold_mean_mae"] - row["mtl_fold_mean_mae"]
            row["fold_mean_mtl_gain_percent"] = gain(row["stl_fold_mean_mae"], row["mtl_fold_mean_mae"])
            paired = comparisons[scheme, backbone, task]
            row["pooled_observed_labels"] = integer(paired, "n")
            if row["pooled_observed_labels"] <= 0:
                raise ValueError("Endpoint observation count must be positive")
            for field in ("pooled_stl_mae", "pooled_mtl_mae", "delta_mae_stl_minus_mtl", "mtl_gain_percent", "bootstrap_ci_low", "bootstrap_ci_high"):
                row[f"pooled_{field}" if not field.startswith("pooled_") else field] = number(paired, field, nonnegative=field in {"pooled_stl_mae", "pooled_mtl_mae"})
            integer(paired, "bootstrap_samples", 10000)
            row["bootstrap_samples"] = 10000
            close(row["pooled_delta_mae_stl_minus_mtl"], row["pooled_stl_mae"] - row["pooled_mtl_mae"], "pooled delta")
            close(row["pooled_mtl_gain_percent"], gain(row["pooled_stl_mae"], row["pooled_mtl_mae"]), "pooled percentage")
            if row["pooled_bootstrap_ci_low"] > row["pooled_bootstrap_ci_high"]:
                raise ValueError("Bootstrap interval endpoints are reversed")
            endpoint_rows.append(row)

        selected = [row for row in endpoint_rows if row["scheme"] == scheme and row["backbone"] == backbone]
        for mode in MODES:
            close(summary[f"{mode}_macro_mean"], sum(row[f"{mode}_fold_mean_mae"] for row in selected) / 8, "eight-endpoint macro mean")
            six = [row for row in selected if row["endpoint"] not in {"MP-K", "MP-VDK"}]
            close(summary[f"{mode}_six_macro_mean"], sum(row[f"{mode}_fold_mean_mae"] for row in six) / 6, "six-endpoint macro mean")
            observations = sum(row["pooled_observed_labels"] for row in selected)
            if observations != summary[f"{mode}_observations"]:
                raise ValueError("Endpoint counts do not sum to overall observations")
            close(summary[f"{mode}_micro_mae"], sum(row[f"pooled_{mode}_mae"] * row["pooled_observed_labels"] for row in selected) / observations, "pooled micro-MAE")

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "fixed_endpoint_publication.csv", endpoint_rows)
    write_csv(output / "fixed_overall_publication.csv", overall_rows)
    write_csv(output / "fixed_training_cost_publication.csv", cost_rows)
    for scheme in SCHEMES:
        (output / f"fixed_endpoint_{scheme}.tex").write_text(endpoint_table(endpoint_rows, scheme), encoding="utf-8")
    (output / "fixed_overall_table.tex").write_text(overall_table(overall_rows), encoding="utf-8")
    audit = {
        "status": "PASS", "source_files": {name: sha256(source / name) for name in SOURCES},
        "exporter_sha256": sha256(Path(__file__).resolve()),
        "endpoint_rows": len(endpoint_rows), "overall_rows": len(overall_rows),
        "cost_rows": len(cost_rows), "endpoint_order": list(TASK_NAMES.values()),
        "task_mapping": TASK_NAMES, "source_identifiers_preserved": True,
        "endpoint_estimand": "Unweighted mean and sample SD of five endpoint-specific outer-fold MAEs",
        "macro_estimand": "Equal endpoint weighting within each fold, then mean and sample SD across five folds",
        "six_endpoint_exclusions": ["MP-K", "MP-VDK"],
        "micro_estimand": "Pooled absolute errors across all observed out-of-fold compound--endpoint pairs",
        "endpoint_bootstrap_estimand": "Pooled endpoint STL-minus-MTL MAE; separate from unweighted fold mean difference",
        "bootstrap_samples": 10000, "initialization_caveat": INITIALIZATION_CAVEAT,
        "training_cost_runtime_scope": RUNTIME_SCOPE,
        "prediction_seed_averaging": False, "primary_nested_results_included": False,
        "validation_scope": "Summary consistency and presentation export only; does not validate raw predictions, checkpoints, or source split coverage",
    }
    (output / "publication_export_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: audit[key] for key in ("status", "endpoint_rows", "overall_rows", "cost_rows", "endpoint_order")}, indent=2))


if __name__ == "__main__":
    main()
