#!/usr/bin/env python
"""Build the eight-task GCRI-MTL OOF prediction workbook for NIST structures."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo


DISPLAY_TASK_ORDER = (
    "NP-KV",
    "SP-KV",
    "MP-KV",
    "P-KV",
    "NP-VAN",
    "SP-VAN",
    "MP-VAN",
    "P-VAN",
)

DISPLAY_COLUMNS = {
    "NP-KV": "Nonpolar Kovats",
    "SP-KV": "Semi-nonpolar Kovats",
    "MP-KV": "Midpolar Kovats",
    "P-KV": "Polar Kovats",
    "NP-VAN": "Nonpolar Van den Dool & Kratz",
    "SP-VAN": "Semi-nonpolar Van den Dool & Kratz",
    "MP-VAN": "Midpolar Van den Dool & Kratz",
    "P-VAN": "Polar Van den Dool & Kratz",
}

# The source OOF metadata contains six names whose non-ASCII qualifiers were
# flattened to literal question marks upstream.  Corrections are keyed by the
# immutable InChI and use PubChem's structure-resolved title (retrieved
# 2026-09-16), so no prediction or structure field is inferred or changed.
NAME_CORRECTIONS = {
    "InChI=1S/C14H21F3N2Si/c1-20(2,3)19-9-7-18(8-10-19)13-6-4-5-12(11-13)14(15,16)17/h4-6,11H,7-10H2,1-3H3": {
        "expected_source_name": "N-?(3-?Trifluoromethylpheny?l)?piperazine, N'-trimethylsilyl-",
        "corrected_name": "Trimethyl-[4-[3-(trifluoromethyl)phenyl]piperazin-1-yl]silane",
        "inchikey": "QLUAKBDLQYJSNX-UHFFFAOYSA-N",
        "pubchem_cid": 91701874,
    },
    "InChI=1S/C19H19FN2O/c1-22-10-2-9-19(16-4-6-17(20)7-5-16)18-8-3-14(12-21)11-15(18)13-23-19/h3-8,11,22H,2,9-10,13H2,1H3/t19-/m1/s1": {
        "expected_source_name": "(S)?-??N-?Desmethylcitalopram",
        "corrected_name": "(R)-1-(4-Fluorophenyl)-1-(3-(methylamino)propyl)-1,3-dihydroisobenzofuran-5-carbonitrile",
        "inchikey": "PTJADDMMFYXMMG-LJQANCHMSA-N",
        "pubchem_cid": 12986614,
    },
    "InChI=1S/C8H15BO3/c1-3-4-5-6-9-11-7(2)8(10)12-9/h7H,3-6H2,1-2H3": {
        "expected_source_name": "2(?)-Hydroxypropanoic acid, pentylboronate",
        "corrected_name": "5-Methyl-2-pentyl-1,3,2-dioxaborolan-4-one",
        "inchikey": "DIKOJYMSNFISHX-UHFFFAOYSA-N",
        "pubchem_cid": 529037,
    },
    "InChI=1S/C8H15BO3/c1-6(2)4-5-9-11-7(3)8(10)12-9/h6-7H,4-5H2,1-3H3": {
        "expected_source_name": "2(?)-Hydroxypropanoic acid, isopentylboronate",
        "corrected_name": "5-Methyl-2-(3-methylbutyl)-1,3,2-dioxaborolan-4-one",
        "inchikey": "NTKXULUAHSUJQD-UHFFFAOYSA-N",
        "pubchem_cid": 529036,
    },
    "InChI=1S/C9H16/c1-2-8-5-7-3-4-9(8)6-7/h7-9H,2-6H2,1H3/t7?,8-,9?/m1/s1": {
        "expected_source_name": "2-Ethylnorbornane (endo?)",
        "corrected_name": "(2R)-2-ethylbicyclo[2.2.1]heptane",
        "inchikey": "DEMFSGPWYVAINM-QJAFJHJLSA-N",
        "pubchem_cid": 12602368,
    },
    "InChI=1S/C9H17BO3/c1-3-5-6-7-10-12-8(4-2)9(11)13-10/h8H,3-7H2,1-2H3": {
        "expected_source_name": "2(?)-Hydroxybutanoic acid, pentylboronate",
        "corrected_name": "5-Ethyl-2-pentyl-1,3,2-dioxaborolan-4-one",
        "inchikey": "YITORRQAYXWUFF-UHFFFAOYSA-N",
        "pubchem_cid": 529035,
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_oof(oof_root: Path) -> tuple[pd.DataFrame, list[dict]]:
    frames = []
    sources = []
    required = {
        "fold",
        "row_id",
        "InChI",
        "compound_name",
        "smiles",
        "task_index",
        "task",
        "y_pred",
    }
    for fold in range(5):
        path = oof_root / f"fold{fold}" / f"oof_fold{fold}_all_tasks.csv"
        frame = pd.read_csv(path)
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        if set(frame["fold"].unique()) != {fold}:
            raise ValueError(f"Fold identity mismatch in {path}")
        frames.append(frame)
        sources.append({
            "fold": fold,
            "path": str(path),
            "rows": len(frame),
            "sha256": sha256_file(path),
        })

    combined = pd.concat(frames, ignore_index=True)
    expected_tasks = set(DISPLAY_TASK_ORDER)
    if set(combined["task"].unique()) != expected_tasks:
        raise ValueError("OOF endpoint set does not match the eight-task display set")
    if combined["row_id"].nunique() != 45_718:
        raise ValueError("Expected exactly 45,718 unique OOF structures")
    counts = combined.groupby("row_id").size()
    if counts.min() != 8 or counts.max() != 8:
        raise ValueError("Each OOF structure must have exactly eight endpoint predictions")
    if combined.duplicated(["row_id", "task"]).any():
        raise ValueError("Duplicate row_id/task predictions detected")
    for column in ("InChI", "compound_name", "smiles", "fold"):
        if combined.groupby("row_id")[column].nunique(dropna=False).max() != 1:
            raise ValueError(f"Inconsistent {column} values within a structure")
    if not np.isfinite(pd.to_numeric(combined["y_pred"], errors="coerce")).all():
        raise ValueError("Missing or nonfinite OOF predictions detected")
    return combined, sources


def build_wide(combined: pd.DataFrame):
    identity = (
        combined[["row_id", "fold", "InChI", "compound_name", "smiles"]]
        .drop_duplicates("row_id")
        .set_index("row_id")
    )
    predictions = combined.pivot(index="row_id", columns="task", values="y_pred")
    wide = identity.join(predictions[list(DISPLAY_TASK_ORDER)], how="inner").reset_index()
    if len(wide) != 45_718:
        raise ValueError("Wide OOF table does not contain 45,718 structures")
    if wide["InChI"].duplicated().any():
        raise ValueError("The updated OOF identity table must contain unique InChI values")

    # This is a fresh eight-task result: row order comes only from the current
    # OOF dataset and never from the historical six-task workbook.
    wide = wide.sort_values("row_id", kind="stable")

    question_rows = set(wide.loc[wide["compound_name"].str.contains("?", regex=False), "InChI"])
    if question_rows != set(NAME_CORRECTIONS):
        raise ValueError(
            "Question-mark name set differs from the six audited corrections: "
            f"unexpected={sorted(question_rows - set(NAME_CORRECTIONS))}, "
            f"missing={sorted(set(NAME_CORRECTIONS) - question_rows)}"
        )

    correction_rows = []
    for inchi, correction in NAME_CORRECTIONS.items():
        match = wide["InChI"].eq(inchi)
        source_name = wide.loc[match, "compound_name"].iloc[0]
        if source_name != correction["expected_source_name"]:
            raise ValueError(f"Source name changed for {inchi}: {source_name!r}")
        wide.loc[match, "compound_name"] = correction["corrected_name"]
        correction_rows.append({
            "row_id": int(wide.loc[match, "row_id"].iloc[0]),
            "InChI": inchi,
            "InChIKey": correction["inchikey"],
            "source_compound_name": source_name,
            "corrected_compound_name": correction["corrected_name"],
            "reference": f"PubChem CID {correction['pubchem_cid']}",
            "reference_url": f"https://pubchem.ncbi.nlm.nih.gov/compound/{correction['pubchem_cid']}",
        })

    if wide["compound_name"].str.contains("?", regex=False).any():
        raise ValueError("Literal question marks remain in exported compound names")

    export = wide[["InChI", "compound_name", "smiles", *DISPLAY_TASK_ORDER]].rename(
        columns=DISPLAY_COLUMNS
    )
    audit = {
        "updated_rows": len(export),
        "updated_unique_inchi": export["InChI"].nunique(),
        "name_corrections": len(correction_rows),
        "row_order": "ascending row_id from the updated eight-task OOF data",
    }
    return export, pd.DataFrame(correction_rows).sort_values("row_id"), audit


def write_workbook(
    export: pd.DataFrame,
    corrections: pd.DataFrame,
    provenance: dict,
    output_path: Path,
):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        export.to_excel(writer, sheet_name="combined_all", index=False)
        corrections.to_excel(writer, sheet_name="name_corrections", index=False)
        pd.DataFrame(
            [(key, json.dumps(value) if isinstance(value, (dict, list)) else value)
             for key, value in provenance.items()],
            columns=["Item", "Value"],
        ).to_excel(writer, sheet_name="provenance", index=False)

    workbook = load_workbook(output_path)
    ws = workbook["combined_all"]
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 42
    widths = {"A": 48, "B": 34, "C": 42}
    for column, width in widths.items():
        ws.column_dimensions[column].width = width
    for column in range(4, 12):
        letter = ws.cell(1, column).column_letter
        ws.column_dimensions[letter].width = 24
        for cell in ws[letter][1:]:
            cell.number_format = "0.0000"
    table = Table(displayName="GCRIMTL8TaskOOFPredictions", ref=ws.dimensions)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2", showFirstColumn=False, showLastColumn=False,
        showRowStripes=True, showColumnStripes=False,
    )
    ws.add_table(table)

    corrections_ws = workbook["name_corrections"]
    corrections_ws.freeze_panes = "A2"
    corrections_ws.auto_filter.ref = corrections_ws.dimensions
    for cell in corrections_ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for column, width in {"A": 10, "B": 52, "C": 30, "D": 48, "E": 66, "F": 22, "G": 48}.items():
        corrections_ws.column_dimensions[column].width = width
    for row in corrections_ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    provenance_ws = workbook["provenance"]
    provenance_ws.freeze_panes = "A2"
    provenance_ws.column_dimensions["A"].width = 34
    provenance_ws.column_dimensions["B"].width = 120
    for cell in provenance_ws[1]:
        cell.font = Font(bold=True)
        cell.fill = header_fill
    for row in provenance_ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    workbook.save(output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oof-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    oof_root = Path(args.oof_root)
    output_dir = Path(args.output_dir)
    output_stem = "ExpandedDataset_NIST_Webbook_GCRI_MTL_8task_OOF_predictions_fresh"

    combined, sources = load_oof(oof_root)
    export, corrections, audit = build_wide(combined)
    provenance = {
        "schema_version": 2,
        "model": "GCRI-MTL / PAGTN eight-task",
        "prediction_role": "five-fold out-of-fold prediction",
        "display_task_order": list(DISPLAY_TASK_ORDER),
        "source_oof_files": sources,
        "historical_six_task_workbook_used": False,
        "identity_source": "updated eight-task OOF files only",
        "compound_name_correction_source": "PubChem titles resolved by InChIKey on 2026-09-16",
        **audit,
        "note": "Each structure is predicted by the fold model that excluded it from training.",
    }

    csv_path = output_dir / f"{output_stem}.csv"
    workbook_path = output_dir / f"{output_stem}.xlsx"
    provenance_path = output_dir / f"{output_stem}_provenance.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    export.to_csv(csv_path, index=False)
    write_workbook(export, corrections, provenance, workbook_path)
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    print(json.dumps({
        "workbook": str(workbook_path),
        "csv": str(csv_path),
        "provenance": str(provenance_path),
        **audit,
    }, indent=2))


if __name__ == "__main__":
    main()
