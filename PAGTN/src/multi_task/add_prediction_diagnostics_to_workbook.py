#!/usr/bin/env python3
"""Add fold-specific similarity and RI-range diagnostics to the public workbook."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill


TASKS = (
    "NP-KV",
    "SP-KV",
    "MP-KV",
    "P-KV",
    "NP-VAN",
    "SP-VAN",
    "MP-VAN",
    "P-VAN",
)

SOURCE_PREDICTION_COLUMNS = {
    "NP-KV": "Nonpolar Kovats predicted RI",
    "SP-KV": "Semi-nonpolar Kovats predicted RI",
    "MP-KV": "Midpolar Kovats predicted RI",
    "P-KV": "Polar Kovats predicted RI",
    "NP-VAN": "Nonpolar Van den Dool & Kratz predicted RI",
    "SP-VAN": "Semi-nonpolar Van den Dool & Kratz predicted RI",
    "MP-VAN": "Midpolar Van den Dool & Kratz predicted RI",
    "P-VAN": "Polar Van den Dool & Kratz predicted RI",
}

PUBLIC_TASKS = {
    "NP-KV": "NP-K",
    "SP-KV": "SNP-K",
    "MP-KV": "MP-K",
    "P-KV": "P-K",
    "NP-VAN": "NP-VDK",
    "SP-VAN": "SNP-VDK",
    "MP-VAN": "MP-VDK",
    "P-VAN": "P-VDK",
}

PUBLIC_PREDICTION_COLUMNS = {
    task: f"{PUBLIC_TASKS[task]}_Predicted_RI" for task in TASKS
}


def range_flag_column(task: str) -> str:
    return f"{PUBLIC_TASKS[task]}_Within_InnerTrain_RI_Range"

EXPECTED_MOLECULES = 45_718


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def load_source_workbook(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path, sheet_name="predictions")
    expected = {"InChI", "compound_name", "smiles", *SOURCE_PREDICTION_COLUMNS.values()}
    require(expected.issubset(frame.columns), "Public workbook has unexpected columns")
    require(len(frame) == EXPECTED_MOLECULES, "Public workbook row count mismatch")
    require(frame["InChI"].nunique() == EXPECTED_MOLECULES, "Workbook InChI values are not unique")
    return frame


def load_diagnostics(
    wide_path: Path,
    similarity_path: Path,
    dataset_path: Path,
    split_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    wide = pd.read_csv(wide_path).sort_values("row_id", kind="stable")
    similarity = pd.read_csv(similarity_path)
    dataset = pd.read_csv(dataset_path).reset_index(drop=True)
    split = json.loads(split_path.read_text(encoding="utf-8"))

    require(len(wide) == EXPECTED_MOLECULES, "Wide prediction row count mismatch")
    require(wide["row_id"].nunique() == EXPECTED_MOLECULES, "Prediction row_id is not unique")
    require(wide["inchi"].nunique() == EXPECTED_MOLECULES, "Prediction InChI is not unique")
    require(len(similarity) == EXPECTED_MOLECULES, "Similarity row count mismatch")
    require(similarity["row_id"].nunique() == EXPECTED_MOLECULES, "Similarity row_id is not unique")
    require(len(dataset) == EXPECTED_MOLECULES, "Dataset row count mismatch")
    require(split["dataset_sha256"] == sha256(dataset_path), "Dataset hash differs from split manifest")

    diagnostics = wide[["row_id", "inchi", "fold"]].merge(
        similarity[["row_id", "fold", "nearest_inner_training_tanimoto"]],
        on=["row_id", "fold"],
        how="left",
        validate="one_to_one",
    )
    require(diagnostics["nearest_inner_training_tanimoto"].notna().all(), "Missing similarity value")
    require(
        diagnostics["nearest_inner_training_tanimoto"].between(0.0, 1.0).all(),
        "Similarity outside [0, 1]",
    )

    range_rows: list[dict] = []
    for fold_payload in split["folds"]:
        fold = int(fold_payload["fold"])
        inner_ids = np.asarray(fold_payload["inner_train_row_ids"], dtype=int)
        require(len(inner_ids) == len(set(inner_ids.tolist())), f"Duplicate inner-training rows in fold {fold}")
        for task in TASKS:
            observed = pd.to_numeric(dataset.loc[inner_ids, task], errors="raise").eq(1)
            values = pd.to_numeric(
                dataset.loc[inner_ids[observed.to_numpy()], f"{task}_value"], errors="raise"
            ).dropna()
            require(len(values) > 0, f"No inner-training labels for {task}, fold {fold}")
            require(np.isfinite(values.to_numpy()).all(), f"Nonfinite inner-training RI for {task}, fold {fold}")
            range_rows.append(
                {
                    "Prediction_Fold": fold,
                    "Endpoint": PUBLIC_TASKS[task],
                    "InnerTrain_Label_Count": int(len(values)),
                    "InnerTrain_RI_Min": float(values.min()),
                    "InnerTrain_RI_Max": float(values.max()),
                }
            )

    ranges = pd.DataFrame(range_rows)
    require(len(ranges) == 40, "Expected five folds by eight endpoints")

    for task in TASKS:
        task_ranges = ranges.loc[
            ranges["Endpoint"].eq(PUBLIC_TASKS[task])
        ].set_index("Prediction_Fold")
        lower = diagnostics["fold"].map(task_ranges["InnerTrain_RI_Min"])
        upper = diagnostics["fold"].map(task_ranges["InnerTrain_RI_Max"])
        predictions = pd.to_numeric(wide[f"{task}_predicted_ri"], errors="raise")
        require(np.isfinite(predictions.to_numpy()).all(), f"Nonfinite prediction for {task}")
        diagnostics[range_flag_column(task)] = (
            predictions.ge(lower) & predictions.le(upper)
        )

    diagnostics = diagnostics.rename(
        columns={
            "inchi": "InChI",
            "fold": "Prediction_Fold",
            "nearest_inner_training_tanimoto": "Max_InnerTrain_Tanimoto",
        }
    )
    validation = {
        "molecules": int(len(diagnostics)),
        "folds": sorted(map(int, diagnostics["Prediction_Fold"].unique())),
        "similarity_min": float(diagnostics["Max_InnerTrain_Tanimoto"].min()),
        "similarity_median": float(diagnostics["Max_InnerTrain_Tanimoto"].median()),
        "similarity_max": float(diagnostics["Max_InnerTrain_Tanimoto"].max()),
        "within_range_counts": {
            task: int(diagnostics[range_flag_column(task)].sum())
            for task in TASKS
        },
    }
    return diagnostics, ranges, validation


def write_updated_workbook(
    source_path: Path,
    output_path: Path,
    source_frame: pd.DataFrame,
    diagnostics: pd.DataFrame,
    ranges: pd.DataFrame,
) -> None:
    merged = source_frame.merge(diagnostics, on="InChI", how="left", validate="one_to_one")
    require(len(merged) == EXPECTED_MOLECULES, "Workbook merge changed the row count")
    require(merged["Prediction_Fold"].notna().all(), "Workbook merge left missing diagnostics")

    # Confirm that none of the eight released prediction columns changes.
    for task, source_column in SOURCE_PREDICTION_COLUMNS.items():
        original = pd.to_numeric(source_frame[source_column], errors="raise").to_numpy(float)
        updated = pd.to_numeric(merged[source_column], errors="raise").to_numpy(float)
        require(np.array_equal(original, updated), f"Prediction values changed for {task}")

    workbook = openpyxl.load_workbook(source_path)
    predictions_ws = workbook["predictions"]
    header_renames = {
        "compound_name": "Compound_Name",
        "smiles": "SMILES",
        **{
            SOURCE_PREDICTION_COLUMNS[task]: PUBLIC_PREDICTION_COLUMNS[task]
            for task in TASKS
        },
    }
    for cell in predictions_ws[1]:
        if cell.value in header_renames:
            cell.value = header_renames[cell.value]

    existing_headers = [cell.value for cell in predictions_ws[1]]
    prediction_diagnostic_headers = [
        "Prediction_Fold",
        "Max_InnerTrain_Tanimoto",
    ]
    range_flag_headers = [range_flag_column(task) for task in TASKS]
    require(
        not (set(existing_headers) & set(prediction_diagnostic_headers + range_flag_headers)),
        "Workbook already contains diagnostics",
    )

    start_column = predictions_ws.max_column + 1
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for offset, header in enumerate(prediction_diagnostic_headers):
        column = start_column + offset
        cell = predictions_ws.cell(1, column, header)
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    diagnostic_values = merged[prediction_diagnostic_headers]
    for row_offset, row in enumerate(diagnostic_values.itertuples(index=False, name=None), start=2):
        for column_offset, value in enumerate(row, start=start_column):
            predictions_ws.cell(row_offset, column_offset, value)

    predictions_ws.auto_filter.ref = predictions_ws.dimensions
    predictions_ws.column_dimensions[predictions_ws.cell(1, start_column).column_letter].width = 15
    similarity_letter = predictions_ws.cell(1, start_column + 1).column_letter
    predictions_ws.column_dimensions[similarity_letter].width = 24
    for cell in predictions_ws[similarity_letter][1:]:
        cell.number_format = "0.0000"
    if "prediction_diagnostics" in workbook.sheetnames:
        del workbook["prediction_diagnostics"]
    prediction_diagnostics_ws = workbook.create_sheet("prediction_diagnostics")
    public_diagnostic_headers = ["InChI", "Prediction_Fold", *range_flag_headers]
    for column, name in enumerate(public_diagnostic_headers, start=1):
        prediction_diagnostics_ws.cell(1, column, name)
    public_diagnostics = merged[public_diagnostic_headers]
    for row_idx, row in enumerate(
        public_diagnostics.itertuples(index=False, name=None), start=2
    ):
        for column, value in enumerate(row, start=1):
            prediction_diagnostics_ws.cell(row_idx, column, value)
    prediction_diagnostics_ws.freeze_panes = "A2"
    prediction_diagnostics_ws.auto_filter.ref = prediction_diagnostics_ws.dimensions
    prediction_diagnostics_ws.column_dimensions["A"].width = 54
    prediction_diagnostics_ws.column_dimensions["B"].width = 16
    for column in range(3, len(public_diagnostic_headers) + 1):
        letter = prediction_diagnostics_ws.cell(1, column).column_letter
        prediction_diagnostics_ws.column_dimensions[letter].width = 24
    for cell in prediction_diagnostics_ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    if "diagnostic_ranges" in workbook.sheetnames:
        del workbook["diagnostic_ranges"]
    ranges_ws = workbook.create_sheet("diagnostic_ranges")
    for column, name in enumerate(ranges.columns, start=1):
        ranges_ws.cell(1, column, name)
    for row_idx, row in enumerate(ranges.itertuples(index=False, name=None), start=2):
        for column, value in enumerate(row, start=1):
            ranges_ws.cell(row_idx, column, value)
    ranges_ws.freeze_panes = "A2"
    ranges_ws.auto_filter.ref = ranges_ws.dimensions
    ranges_ws.column_dimensions["A"].width = 16
    ranges_ws.column_dimensions["B"].width = 14
    ranges_ws.column_dimensions["C"].width = 23
    ranges_ws.column_dimensions["D"].width = 20
    ranges_ws.column_dimensions["E"].width = 20
    for cell in ranges_ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for column in (4, 5):
        for cell in ranges_ws.iter_cols(min_col=column, max_col=column, min_row=2):
            for item in cell:
                item.number_format = "0.0000"

    readme_ws = workbook["README"]
    readme = {readme_ws.cell(row, 1).value: row for row in range(2, readme_ws.max_row + 1)}
    if "Resource version" in readme:
        readme_ws.cell(readme["Resource version"], 2, "Version 1")
    if "Generation date" in readme:
        readme_ws.cell(readme["Generation date"], 2, date.today().isoformat())
    if "Reliability analyses" in readme:
        readme_ws.cell(
            readme["Reliability analyses"],
            2,
            "The predictions sheet provides fold-specific molecular similarity; prediction_diagnostics provides endpoint-specific inner-training RI-range flags; diagnostic_ranges provides the ranges and label counts used to derive those flags.",
        )
    if "Endpoint order" in readme:
        readme_ws.cell(
            readme["Endpoint order"],
            2,
            "NP-K; SNP-K; MP-K; P-K; NP-VDK; SNP-VDK; MP-VDK; P-VDK.",
        )
    if "Prediction procedure" in readme:
        readme_ws.cell(
            readme["Prediction procedure"],
            2,
            "Molecule-disjoint fivefold outer-test inference. Each molecule was predicted only by the corresponding outer-test fold model and was excluded from that model's fitting and checkpoint selection.",
        )
    additions = [
        (
            "Prediction_Fold",
            "Corresponding outer-test fold whose molecule-excluded PAGTN model generated all eight predictions for the molecule.",
        ),
        (
            "Max_InnerTrain_Tanimoto",
            "Maximum Morgan-fingerprint Tanimoto similarity (radius 2, 2048 bits, chirality disabled) to molecules in the corresponding fold-specific inner-training partition; inner-validation and outer-test molecules were excluded.",
        ),
        (
            "Endpoint-specific RI-range flags",
            "Stored in prediction_diagnostics. TRUE when the predicted RI lies between the minimum and maximum observed RI labels for that endpoint in the corresponding fold-specific inner-training partition, inclusive. Exact ranges and counts are listed in diagnostic_ranges.",
        ),
        (
            "Diagnostic limitation",
            "Similarity values and RI-range flags are descriptive diagnostics, not calibrated uncertainty estimates or formal applicability-domain guarantees.",
        ),
        (
            "Endpoint codes",
            "NP, SNP, MP, and P denote nonpolar, semi-nonpolar, midpolar, and polar; K and VDK denote Kovats and Van den Dool and Kratz indices.",
        ),
    ]
    existing_items = {readme_ws.cell(row, 1).value for row in range(2, readme_ws.max_row + 1)}
    for item, description in additions:
        if item not in existing_items:
            readme_ws.append((item, description))
    readme_ws.column_dimensions["A"].width = 34
    readme_ws.column_dimensions["B"].width = 120
    for row in readme_ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    preferred_order = [
        predictions_ws,
        prediction_diagnostics_ws,
        ranges_ws,
        readme_ws,
    ]
    remaining_sheets = [sheet for sheet in workbook.worksheets if sheet not in preferred_order]
    workbook._sheets = preferred_order + remaining_sheets

    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", required=True, type=Path)
    parser.add_argument("--wide", required=True, type=Path)
    parser.add_argument("--similarity", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audit-output", required=True, type=Path)
    args = parser.parse_args()

    source_sha = sha256(args.workbook)
    source_frame = load_source_workbook(args.workbook)
    diagnostics, ranges, validation = load_diagnostics(
        args.wide, args.similarity, args.dataset, args.split
    )
    write_updated_workbook(
        args.workbook, args.output, source_frame, diagnostics, ranges
    )

    # Re-open the generated workbook and verify its public structure.
    generated = pd.read_excel(args.output, sheet_name="predictions")
    require(len(generated) == EXPECTED_MOLECULES, "Generated workbook row count mismatch")
    require(generated["Max_InnerTrain_Tanimoto"].notna().all(), "Generated workbook has missing similarity")
    prediction_columns = [PUBLIC_PREDICTION_COLUMNS[task] for task in TASKS]
    require(set(prediction_columns).issubset(generated.columns), "Generated workbook has inconsistent prediction headers")
    flag_columns = [range_flag_column(task) for task in TASKS]
    generated_diagnostics = pd.read_excel(args.output, sheet_name="prediction_diagnostics")
    require(len(generated_diagnostics) == EXPECTED_MOLECULES, "Generated diagnostic row count mismatch")
    require(not generated_diagnostics[flag_columns].isna().any().any(), "Generated workbook has missing range flags")

    audit = {
        "schema": "gcri_prediction_workbook_diagnostics_v1",
        "status": "PASS",
        "source_workbook": str(args.workbook),
        "source_workbook_sha256": source_sha,
        "output_workbook": str(args.output),
        "output_workbook_sha256": sha256(args.output),
        "inputs": {
            "wide_predictions": {"path": str(args.wide), "sha256": sha256(args.wide)},
            "similarity": {"path": str(args.similarity), "sha256": sha256(args.similarity)},
            "dataset": {"path": str(args.dataset), "sha256": sha256(args.dataset)},
            "split": {"path": str(args.split), "sha256": sha256(args.split)},
        },
        "definitions": {
            "similarity": "maximum Morgan radius-2 2048-bit Tanimoto similarity to the fold-specific inner-training pool; chirality disabled",
            "within_range": "predicted RI within the inclusive minimum--maximum of observed endpoint labels in the fold-specific inner-training partition",
            "interpretation": "descriptive diagnostics, not calibrated uncertainty or formal applicability-domain guarantees",
        },
        "validation": validation,
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
