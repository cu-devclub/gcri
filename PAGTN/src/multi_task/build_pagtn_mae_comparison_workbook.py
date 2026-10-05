#!/usr/bin/env python
"""Build an extensible Excel summary of PAGTN STL and MTL MAE results."""

import argparse
import json
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table, TableStyleInfo


TASK_ORDER = (
    "NP-KV",
    "SP-KV",
    "MP-KV",
    "P-KV",
    "NP-VAN",
    "SP-VAN",
    "MP-VAN",
    "P-VAN",
)
MODEL_ORDER = ("PAGTN-STL", "GCRI-MTL")
MODEL_TITLES = {
    "PAGTN-STL": "Single-Task Learning (PAGTN-STL)",
    "GCRI-MTL": "Multi-Task Learning (GCRI-MTL)",
}
SHORT_LABELS = ("Nonpolar", "Semi-nonpolar", "Midpolar", "Polar")


def load_90_10(stl_root: Path, mtl_metrics_path: Path):
    values = {model: {} for model in MODEL_ORDER}
    counts = {model: {} for model in MODEL_ORDER}
    sources = {model: {} for model in MODEL_ORDER}

    for task in TASK_ORDER:
        path = stl_root / task / "TRAINING_COMPLETE.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        values["PAGTN-STL"][task] = float(payload["validation_metrics"]["val_mae"])
        counts["PAGTN-STL"][task] = int(payload["validation_metrics"]["val_count"])
        sources["PAGTN-STL"][task] = str(path)

    payload = json.loads(mtl_metrics_path.read_text(encoding="utf-8"))
    internal_order = payload["task_order"]
    for index, task in enumerate(internal_order):
        values["GCRI-MTL"][task] = float(payload["validation_metrics"][f"val_mae_task{index}"])
        counts["GCRI-MTL"][task] = int(payload["validation_metrics"][f"val_count_task{index}"])
        sources["GCRI-MTL"][task] = str(mtl_metrics_path)
    return values, counts, sources


def validate_fold_metrics(frame: pd.DataFrame):
    required = {"task", "fold", "model", "n", "mae"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Fold metrics missing columns: {sorted(missing)}")
    subset = frame[frame["task"].isin(TASK_ORDER) & frame["model"].isin(MODEL_ORDER)].copy()
    subset["fold"] = pd.to_numeric(subset["fold"], errors="raise").astype(int)
    expected = {(task, fold, model) for task in TASK_ORDER for fold in range(5) for model in MODEL_ORDER}
    observed = set(zip(subset["task"], subset["fold"], subset["model"]))
    if observed != expected or len(subset) != len(expected):
        raise ValueError("Fold metrics do not contain exactly one row per task/fold/model")
    return subset


def validate_pooled_metrics(frame: pd.DataFrame):
    subset = frame[
        frame["task"].isin(TASK_ORDER)
        & frame["model"].isin(MODEL_ORDER)
        & frame["scope"].eq("endpoint")
    ].copy()
    expected = {(task, model) for task in TASK_ORDER for model in MODEL_ORDER}
    observed = set(zip(subset["task"], subset["model"]))
    if observed != expected or len(subset) != len(expected):
        raise ValueError("Pooled metrics do not contain exactly one row per task/model")
    return subset


def lookup(frame, model, task, field, fold=None):
    rows = frame[(frame["model"] == model) & (frame["task"] == task)]
    if fold is not None:
        rows = rows[rows["fold"] == fold]
    if len(rows) != 1:
        raise ValueError(f"Expected one {model}/{task}/{fold} row; found {len(rows)}")
    return rows.iloc[0][field]


def add_summary_sheet(workbook, fold, pooled, values_90):
    ws = workbook.active
    ws.title = "PAGTN_MAE_Summary"
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "B5"

    peach = PatternFill("solid", fgColor="FCE4D6")
    blue = PatternFill("solid", fgColor="DDEBF7")
    green = PatternFill("solid", fgColor="E2F0D9")
    gray = PatternFill("solid", fgColor="E7E6E6")
    thin = Side(style="thin", color="808080")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    centered = Alignment(horizontal="center", vertical="center", wrap_text=True)

    ws.merge_cells("A1:S1")
    ws["A1"] = "Path-Augmented Graph Transformer Network (PAGTN): MAE Results"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A1"].fill = peach
    ws["A1"].alignment = centered

    ws.merge_cells("A2:A4")
    ws["A2"] = "Evaluation"
    for start, model in ((2, "PAGTN-STL"), (11, "GCRI-MTL")):
        end = start + 8
        ws.merge_cells(start_row=2, start_column=start, end_row=2, end_column=end)
        cell = ws.cell(2, start, MODEL_TITLES[model])
        cell.font = Font(bold=True, size=12)
        cell.fill = blue if model == "PAGTN-STL" else green
        cell.alignment = centered

        ws.merge_cells(start_row=3, start_column=start, end_row=3, end_column=start + 3)
        ws.cell(3, start, "Kovats")
        ws.merge_cells(start_row=3, start_column=start + 4, end_row=3, end_column=start + 7)
        ws.cell(3, start + 4, "Van den Dool & Kratz")
        ws.merge_cells(start_row=3, start_column=start + 8, end_row=4, end_column=start + 8)
        ws.cell(3, start + 8, "Average")
        for offset, label in enumerate(SHORT_LABELS + SHORT_LABELS):
            ws.cell(4, start + offset, label)

    for row in range(1, 5):
        for column in range(1, 20):
            cell = ws.cell(row, column)
            cell.border = border
            cell.alignment = centered
            if row in (2, 3, 4):
                cell.font = Font(bold=True)

    row_specs = [(f"Fold {fold_index}", "fold", fold_index) for fold_index in range(5)] + [
        ("Five-fold mean", "mean", None),
        ("Pooled OOF", "pooled", None),
        ("Fixed 90/10 validation", "90/10", None),
    ]
    for excel_row, (label, kind, fold_index) in enumerate(row_specs, start=5):
        ws.cell(excel_row, 1, label)
        for model_index, model in enumerate(MODEL_ORDER):
            start = 2 + model_index * 9
            row_values = []
            for task_offset, task in enumerate(TASK_ORDER):
                if kind == "fold":
                    value = float(lookup(fold, model, task, "mae", fold_index))
                elif kind == "mean":
                    value = float(fold[(fold["model"] == model) & (fold["task"] == task)]["mae"].mean())
                elif kind == "pooled":
                    value = float(lookup(pooled, model, task, "mae"))
                else:
                    value = values_90[model][task]
                row_values.append(value)
                ws.cell(excel_row, start + task_offset, value)
            ws.cell(excel_row, start + 8, sum(row_values) / len(row_values))
        fill = gray if kind == "mean" else green if kind == "pooled" else peach if kind == "90/10" else None
        for column in range(1, 20):
            cell = ws.cell(excel_row, column)
            cell.border = border
            cell.alignment = centered
            if column > 1:
                cell.number_format = "0.00"
            if fill:
                cell.fill = fill
                cell.font = Font(bold=True)

    ws.column_dimensions["A"].width = 25
    for column in range(2, 20):
        ws.column_dimensions[get_column_letter(column)].width = 15
    ws.row_dimensions[1].height = 24
    ws.row_dimensions[4].height = 32
    ws.auto_filter.ref = "A4:S12"


def add_long_sheet(workbook, fold, pooled, values_90, counts_90, sources_90, fold_source, pooled_source):
    ws = workbook.create_sheet("Long_Data")
    headers = ["Architecture", "Model", "Evaluation", "Fold", "Endpoint", "N", "MAE", "Source"]
    ws.append(headers)
    rows = []
    for model in MODEL_ORDER:
        for task in TASK_ORDER:
            for fold_index in range(5):
                rows.append([
                    "PAGTN", model, "Five-fold CV", fold_index, task,
                    int(lookup(fold, model, task, "n", fold_index)),
                    float(lookup(fold, model, task, "mae", fold_index)), str(fold_source),
                ])
            rows.append([
                "PAGTN", model, "Five-fold pooled OOF", "Pooled", task,
                int(lookup(pooled, model, task, "n")), float(lookup(pooled, model, task, "mae")), str(pooled_source),
            ])
            rows.append([
                "PAGTN", model, "Fixed 90/10 validation", "90/10", task,
                counts_90[model][task], values_90[model][task], sources_90[model][task],
            ])
    for row in rows:
        ws.append(row)
    table = Table(displayName="PAGTNMAELongData", ref=f"A1:H{ws.max_row}")
    table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True, showColumnStripes=False)
    ws.add_table(table)
    ws.freeze_panes = "A2"
    ws.column_dimensions["A"].width = 14
    ws.column_dimensions["B"].width = 15
    ws.column_dimensions["C"].width = 25
    ws.column_dimensions["D"].width = 12
    ws.column_dimensions["E"].width = 14
    ws.column_dimensions["F"].width = 10
    ws.column_dimensions["G"].width = 14
    ws.column_dimensions["H"].width = 80
    for cell in ws["G"][1:]:
        cell.number_format = "0.0000"


def add_notes_sheet(workbook):
    ws = workbook.create_sheet("Notes")
    notes = [
        ("Metric", "Mean absolute error (MAE); lower is better."),
        ("Display order", ", ".join(TASK_ORDER)),
        ("Five-fold mean", "Arithmetic mean of the five independently calculated fold MAEs."),
        ("Pooled OOF", "MAE calculated over all matched out-of-fold observations; this is the preferred overall five-fold endpoint result."),
        ("Five-fold dataset", "Historical eight-task dataset with 45,718 structures and 56,952 endpoint observations."),
        ("90/10 dataset", "Leakage-controlled dataset with 45,626 structures after removing external-set connectivity overlaps."),
        ("90/10 interpretation", "Internal checkpoint-selection validation, not an independent external test."),
        ("Midpolar caution", "The 90/10 validation set contains only 7 MP-KV and 4 MP-VAN labels."),
        ("Extensibility", "Append future DeepGCN, UniRT, and baseline results to Long_Data using the same endpoint names and display order."),
        ("Internal order", "Model/checkpoint tensor order is unchanged; presentation values are mapped explicitly by endpoint name."),
    ]
    ws.append(["Item", "Description"])
    for item, description in notes:
        ws.append([item, description])
    ws.freeze_panes = "A2"
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 120
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws["A1"].font = ws["B1"].font = Font(bold=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-metrics", required=True)
    parser.add_argument("--pooled-metrics", required=True)
    parser.add_argument("--stl-90-root", required=True)
    parser.add_argument("--mtl-90-metrics", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    fold_path = Path(args.fold_metrics)
    pooled_path = Path(args.pooled_metrics)
    stl_root = Path(args.stl_90_root)
    mtl_path = Path(args.mtl_90_metrics)
    fold = validate_fold_metrics(pd.read_csv(fold_path))
    pooled = validate_pooled_metrics(pd.read_csv(pooled_path))
    values_90, counts_90, sources_90 = load_90_10(stl_root, mtl_path)

    workbook = Workbook()
    add_summary_sheet(workbook, fold, pooled, values_90)
    add_long_sheet(workbook, fold, pooled, values_90, counts_90, sources_90, fold_path, pooled_path)
    add_notes_sheet(workbook)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output)
    print(output)


if __name__ == "__main__":
    main()
