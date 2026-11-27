"""Reconstruct and audit the historical paper-aligned midpolar data without editing inputs.

Only files under --output-dir are written. No PubChem requests, fitting, or job changes occur.
The historical identity map and canonical-SMILES output are reused, not re-resolved.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import importlib.metadata
import json
import math
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def clean(value):
    return re.sub(r"\s+", " ", value or "").strip()


def normalized_doi(value):
    return re.sub(r"^(?:https?://)?(?:dx\.)?doi\.org/", "", clean(value), flags=re.I).lower()


def normalized_ri(value):
    value = clean(value).lower()
    if "kovats" in value or "kováts" in value:
        return "kovats"
    if "van den dool" in value or "kratz" in value:
        return "van"
    return "unknown"


def normalized_mode(value):
    value = clean(value).lower()
    if "isothermal" in value:
        return "isothermal"
    if "program" in value or "ramp" in value:
        return "ramp"
    return "unknown"


def normalized_column(value):
    value = clean(value).translate(str.maketrans({c: "-" for c in "‐‑‒–—−"}))
    value = re.sub(r"\s*-\s*", "-", value)
    names = {x.lower(): x for x in ["DB-1701", "DB-1701MS", "Rtx-1701", "Rxi-1701Sil MS", "TG-1701MS", "HP-1701", "BPX-70", "DB-624", "DB-624UI", "Rtx-624", "Rxi-624Sil MS", "DB-50", "HP-50"]}
    return names.get(value.lower(), value)


def quantile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * fraction
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def joined(values):
    return "; ".join(sorted(set(v for v in values if v)))


def components(observations, field):
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    for row in observations:
        molecule, source = "m:" + row["audit_inchi"], "s:" + row[field]
        parent[find(molecule)] = find(source)
    groups = collections.defaultdict(lambda: {"molecules": set(), "sources": set(), "target_keys": set()})
    for node in list(parent):
        group = groups[find(node)]
        group["molecules" if node.startswith("m:") else "sources"].add(node[2:])
    for row in observations:
        groups[find("m:" + row["audit_inchi"])]["target_keys"].add((row["audit_inchi"], row["audit_endpoint"]))
    result, membership = [], []
    for index, group in enumerate(sorted(groups.values(), key=lambda g: (-len(g["molecules"]), sorted(g["sources"])))):
        counts = collections.Counter(endpoint for _, endpoint in group["target_keys"])
        component = f"{field.replace('audit_', '')}_{index}"
        result.append({"component": component, "molecules": len(group["molecules"]), "sources_or_columns": joined(group["sources"]), "MP-K_labels": counts["MP-KV"], "MP-VDK_labels": counts["MP-VAN"]})
        membership.extend({"component": component, "inchi": value} for value in sorted(group["molecules"]))
    coverage = {endpoint: sum(row[key] > 0 for row in result) for endpoint, key in [("MP-K", "MP-K_labels"), ("MP-VDK", "MP-VDK_labels")]}
    return result, membership, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(r"C:\Users\nang\PredictRI"))
    parser.add_argument("--pdf-root", type=Path, default=Path(r"D:\PredictRetentionIndex\8tasks\IncludingMidPolar\DataCollections\Papers"))
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--pdf-deps", type=Path, default=Path(r"C:\Users\nang\PredictRI\PAGTN_server_update\fixed_structural_v2\results_20261123\reviewer1_structural_update\render_deps"))
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    source = args.project_root / "6tasks_DataPreprocessing" / "midpolar_paper_aligned"
    paths = {
        "raw_snapshot": source / "00_raw_copy.csv",
        "identity_map": source / "06_midpolar_identity_map.csv",
        "historical_rdkit_failure_audit": source / "08_rdkit_conversion_failures.csv",
        "historical_unsupported_atom_audit": source / "13_excluded_unsupported_heavy_atoms.csv",
        "historical_aggregation_audit": source / "11_compound_endpoint_aggregation_audit.csv",
        "historical_qc_summary": source / "14_qc_summary.csv",
        "model_midpolar": args.project_root / "6tasks_DataPreprocessing" / "midpolar_2task_paper_aligned.csv",
        "nist_model_reference": args.project_root / "6tasks_Dataset_Characterization" / "Multi-Task-TRAIN.csv",
        "combined_model_matrix": args.project_root / "8tasks_DataPreprocessing" / "combined_outputs" / "multi_task_8RI_NIST_midpolar_full.csv",
        "preprocessing_notebook": args.project_root / "6tasks_DataPreprocessing" / "midpolar_ri_cleaning_paper_aligned.ipynb",
        "ruther_pdf": args.pdf_root / "Retention index database for identification of general green leaf.pdf",
        "safa_pdf": args.pdf_root / "Unified Linear and Nonlinear Models for Retention Prediction.pdf",
        "kortvelyesi_pdf": args.pdf_root / "Correlation between retention indices and quantum-chemical.pdf",
    }
    input_manifest = [{"role": role, "path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for role, path in paths.items()]
    raw, raw_columns = read_csv(paths["raw_snapshot"])
    identities, _ = read_csv(paths["identity_map"])
    historical, _ = read_csv(paths["historical_aggregation_audit"])
    model, _ = read_csv(paths["model_midpolar"])
    nist_model, _ = read_csv(paths["nist_model_reference"])
    combined, _ = read_csv(paths["combined_model_matrix"])
    identity_map = {clean(r["compound_name"]): r for r in identities}
    assert len(identity_map) == len(identities) == 212
    model_map = {r["inchi"]: r for r in model}
    combined_map = {r["inchi"]: r for r in combined}
    nist_map = {r["inchi"]: r for r in nist_model}
    historical_map = {(r["InChI"], r["endpoint"]): r for r in historical}
    assert len(model_map) == len(model) == 131
    assert len(combined_map) == len(combined) == 45718
    assert len(nist_map) == len(nist_model) == 45706
    shared_inchis = set(model_map).intersection(nist_map)
    new_inchis = set(model_map).difference(nist_map)
    assert len(shared_inchis) == 119 and len(new_inchis) == 12
    assert set(nist_map).union(model_map) == set(combined_map)
    assert all(model_map[inchi]["smiles"] == nist_map[inchi]["smiles"] for inchi in shared_inchis)
    rejects, candidates, retained = [], [], []
    counts = collections.Counter()
    ruther_doi, safa_doi = "10.1016/s0021-9673(00)00618-x", "10.1007/s42250-022-00495-1"
    for index, original in enumerate(raw, start=1):
        row = dict(original)
        row["audit_raw_csv_row"] = index
        values = {key: clean(value) for key, value in original.items()}
        if not any(values[key] for key in ["compound_name", "column", "ri_value", "ri_system"]):
            row.update(audit_rejection_stage="blank_core", audit_rejection_reason="All four core fields are empty")
            rejects.append(row); counts["blank_core"] += 1; continue
        try:
            ri_value = float(values["ri_value"])
        except ValueError:
            ri_value = float("nan")
        if not math.isfinite(ri_value) or not 200 <= ri_value <= 4000:
            row.update(audit_rejection_stage="invalid_ri", audit_rejection_reason="RI missing, nonnumeric, or outside [200,4000]")
            rejects.append(row); counts["invalid_ri"] += 1; continue
        system, mode = normalized_ri(values["ri_system"]), normalized_mode(values["temperature_mode"])
        row.update(audit_ri_value=ri_value, audit_ri_system=system, audit_temperature_mode=mode,
                   audit_column=normalized_column(values["column"]), audit_source_doi=normalized_doi(values["doi"]))
        if not ((system == "kovats" and mode == "isothermal") or (system == "van" and mode == "ramp")):
            row.update(audit_rejection_stage="ri_temperature_pair", audit_rejection_reason="Historical RI-definition/temperature-mode criterion")
            rejects.append(row); counts["ri_temperature_pair"] += 1; continue
        row["audit_endpoint"] = "MP-KV" if system == "kovats" else "MP-VAN"
        candidates.append(row)
        identity = identity_map[values["compound_name"]]
        if not identity["InChI"]:
            row.update(audit_rejection_stage="unresolved_structure", audit_rejection_reason="No historical PubChem InChI")
            rejects.append(row); counts["unresolved_structure"] += 1; continue
        inchi = identity["InChI"]
        assert inchi in model_map
        row.update(audit_inchi=inchi, audit_inchikey=identity["InChIKey"], audit_pubchem_cid=identity["pubchem_cid"],
                   audit_resolution_method=identity["resolution_method"], audit_lookup_name=identity["query_name_used"],
                   audit_canonical_smiles_from_model=model_map[inchi]["smiles"], audit_independent_replicate_status="Not established")
        retained.append(row)
    rdkit_failures, _ = read_csv(paths["historical_rdkit_failure_audit"])
    unsupported_atoms, _ = read_csv(paths["historical_unsupported_atom_audit"])
    assert len(rdkit_failures) == len(unsupported_atoms) == 0
    assert (len(raw), counts["blank_core"], counts["invalid_ri"], counts["ri_temperature_pair"], len(candidates), counts["unresolved_structure"], len(retained)) == (719, 121, 0, 244, 354, 17, 337)
    exact_key = lambda r: (r["audit_inchi"], r["audit_column"], r["audit_ri_value"], r["audit_endpoint"])
    exact_counts = collections.Counter(exact_key(r) for r in retained)
    grouped = collections.defaultdict(list)
    for row in retained:
        grouped[(row["audit_inchi"], row["audit_endpoint"])].append(row)
    target_rows = []
    for (inchi, endpoint), rows in sorted(grouped.items()):
        values = [r["audit_ri_value"] for r in rows]
        mean = statistics.fmean(values)
        sd = statistics.stdev(values) if len(values) > 1 else None
        old = historical_map[(inchi, endpoint)]
        assert math.isclose(mean, float(old["ri_mean"]), abs_tol=1e-8)
        assert len(rows) == int(old["n_measurements"])
        assert sd is None and not old["ri_std"] or sd is not None and math.isclose(sd, float(old["ri_std"]), abs_tol=1e-8)
        assert math.isclose(mean, float(model_map[inchi][endpoint + "_value"]), abs_tol=1e-8)
        assert math.isclose(mean, float(combined_map[inchi][endpoint + "_value"]), abs_tol=1e-8)
        sources = sorted(set(r["audit_source_doi"] for r in rows))
        columns = sorted(set(r["audit_column"] for r in rows))
        target = {"inchi": inchi, "endpoint_internal": endpoint, "endpoint_display": "MP-K" if endpoint == "MP-KV" else "MP-VDK",
                  "historical_target_mean": mean, "n_curated_observations": len(values), "sample_sd_curated_observations": sd,
                  "minimum": min(values), "maximum": max(values), "range": max(values) - min(values),
                  "source_count": len(sources), "column_count": len(columns), "source_dois": joined(sources), "columns": joined(columns),
                  "ri_source_labels": joined(clean(r["ri_source"]) for r in rows),
                  "exact_repeat_rows": sum(exact_counts[exact_key(r)] > 1 for r in rows),
                  "dispersion_interpretation": "Across curated observations/conditions/literature; not independent replicate precision"}
        target_rows.append(target)
        for row in rows:
            flags = []
            if exact_counts[exact_key(row)] > 1: flags.append("EXACT_VALUE_REPEAT_RETAINED")
            if "literature" in clean(row["ri_source"]).lower(): flags.append("LITERATURE_DERIVED_VALUE")
            if clean(row["column_dims"]) in {"", "-"}: flags.append("COLUMN_DIMENSIONS_MISSING")
            if row["audit_source_doi"] == ruther_doi:
                flags.extend(["RUTHER_CONDITION_SEQUENCE_REQUIRES_REVIEW", "SOURCE_HOLD_TIME_CONFLICT_3_VS_4_MIN"])
                if int(float(row["No."])) != 1: flags.extend(["START_TEMPERATURE_DIFFERS_FROM_TABLE1", "COLUMN_LENGTH_DIFFERS_FROM_TABLE1"])
            if row["audit_source_doi"] == safa_doi: flags.append("SAFA_PUBLISHED_TABLE_REQUIRES_UPSTREAM_CHECK")
            row.update(audit_target_mean=mean, audit_target_n=len(values), audit_target_sd=sd,
                       audit_target_source_count=len(sources), audit_target_column_count=len(columns), audit_quality_flags=";".join(flags))
    assert len(grouped) == 132 and sum(r["n_curated_observations"] for r in target_rows) == 337
    assert collections.Counter(r["endpoint_internal"] for r in target_rows) == {"MP-KV": 78, "MP-VAN": 54}
    assert sum(exact_counts[exact_key(r)] > 1 for r in retained) == 135
    ledger = [
        {"stage": "Raw CSV physical rows", "unit": "rows", "entered": 719, "excluded": 0, "remaining": 719, "basis": "Raw snapshot"},
        {"stage": "Blank padding/core rows", "unit": "observations", "entered": 719, "excluded": 121, "remaining": 598, "basis": "All compound/column/RI/system fields empty"},
        {"stage": "RI numeric/range filter", "unit": "observations", "entered": 598, "excluded": 0, "remaining": 598, "basis": "Numeric RI in [200,4000]"},
        {"stage": "RI-definition/temperature pairing", "unit": "observations", "entered": 598, "excluded": 244, "remaining": 354, "basis": "Kovats/isothermal or VDK/programmed; 244 excluded rows were Kovats/programmed"},
        {"stage": "Historical identity resolution", "unit": "observations", "entered": 354, "excluded": 17, "remaining": 337, "basis": "Historical PubChem identity map; no new queries"},
        {"stage": "RDKit conversion", "unit": "observations", "entered": 337, "excluded": 0, "remaining": 337, "basis": "Historical zero-failure audit; all retained identities map to model canonical SMILES; no fresh RDKit conversion"},
        {"stage": "Exact-value repeats", "unit": "observations", "entered": 337, "excluded": 0, "remaining": 337, "basis": "Historical policy retained all rows; 135 rows participate in exact-key repeat groups"},
        {"stage": "InChI-endpoint arithmetic means", "unit": "labels", "entered": 337, "excluded": 0, "remaining": 132, "basis": "337 observations become 132 targets, not 205 rejected observations"},
        {"stage": "Unsupported atoms", "unit": "molecules", "entered": 131, "excluded": 0, "remaining": 131, "basis": "Historical zero-exclusion audit"},
    ]
    write_csv(out / "sequential_filter_ledger.csv", ledger)
    write_csv(out / "rejected_rows_with_stage.csv", rejects)
    write_csv(out / "retained_observation_target_provenance.csv", sorted(retained, key=lambda r: r["audit_raw_csv_row"]))
    write_csv(out / "target_measurement_variation.csv", target_rows)
    endpoint_summary = []
    for endpoint in ["MP-KV", "MP-VAN"]:
        targets = [r for r in target_rows if r["endpoint_internal"] == endpoint]
        repeats = [r for r in targets if r["n_curated_observations"] > 1]
        sds = [r["sample_sd_curated_observations"] for r in repeats]
        endpoint_summary.append({"endpoint": "MP-K" if endpoint == "MP-KV" else "MP-VDK", "targets": len(targets),
                                 "curated_observations": sum(r["n_curated_observations"] for r in targets), "targets_with_multiple_observations": len(repeats),
                                 "median_observation_count": statistics.median(r["n_curated_observations"] for r in targets), "maximum_observation_count": max(r["n_curated_observations"] for r in targets),
                                 "median_sample_sd_among_repeated_targets": statistics.median(sds), "sd_q25": quantile(sds, .25), "sd_q75": quantile(sds, .75),
                                 "median_range_among_repeated_targets": statistics.median(r["range"] for r in repeats), "max_range": max(r["range"] for r in targets),
                                 "targets_with_multiple_sources": sum(r["source_count"] > 1 for r in targets), "targets_with_multiple_columns": sum(r["column_count"] > 1 for r in targets),
                                 "independent_replicate_precision_estimated": False, "source_quality_review_pending": True})
    write_csv(out / "endpoint_variation_summary.csv", endpoint_summary)
    source_counts = []
    raw_dois = sorted(set(normalized_doi(r["doi"]) for r in raw if clean(r["compound_name"])))
    for doi in raw_dois:
        source_counts.append({"doi": doi, "substantive_raw_rows": sum(normalized_doi(r["doi"]) == doi and bool(clean(r["compound_name"])) for r in raw),
                              "rows_after_endpoint_filter": sum(r["audit_source_doi"] == doi for r in candidates),
                              "retained_observations": sum(r["audit_source_doi"] == doi for r in retained),
                              "MP-K_targets": sum(doi in r["source_dois"].split("; ") and r["endpoint_internal"] == "MP-KV" for r in target_rows),
                              "MP-VDK_targets": sum(doi in r["source_dois"].split("; ") and r["endpoint_internal"] == "MP-VAN" for r in target_rows)})
    write_csv(out / "source_coverage.csv", source_counts)
    feasibility = {}
    for field in ["audit_source_doi", "audit_column"]:
        rows, membership, coverage = components(retained, field)
        label = "source" if field == "audit_source_doi" else "column"
        write_csv(out / f"{label}_molecule_components.csv", rows)
        write_csv(out / f"{label}_molecule_membership.csv", membership)
        feasibility[label] = {"connected_components": len(rows), "components_with_each_endpoint": coverage,
                              "strict_fivefold_all_midpolar_labels_feasible": all(n >= 5 for n in coverage.values()),
                              "strict_train_validation_test_all_midpolar_endpoints_feasible": all(n >= 3 for n in coverage.values()),
                              "interpretation": "Whole-source/column AND molecule-disjoint partitions with all labels retained; limited holdouts with exclusions are not ruled out"}
    write_json(out / "grouped_partition_feasibility.json", feasibility)
    if args.pdf_deps.is_dir(): sys.path.insert(0, str(args.pdf_deps))
    import pymupdf
    safa = pymupdf.open(paths["safa_pdf"])
    ruther = pymupdf.open(paths["ruther_pdf"])
    kortvelyesi = pymupdf.open(paths["kortvelyesi_pdf"])
    safa_rows = {int(m[1]): {"name": m[2], "values": list(map(float, m[3].split()))} for m in re.finditer(r"(?m)^(\d+)\n([^\n]+)\n((?:\d+\.\d+\n){16})", safa[2].get_text())}
    ruther_rows = {int(m[1]): {"name": m[2], "value": float(m[6])} for m in re.finditer(r"(?m)^\((\d+)\) ([^\n]+)\n(\d+)\n(\d+)\n(\d+)\n(\d+)\n(\d+)\n", ruther[3].get_text())}
    assert len(safa_rows) == len(ruther_rows) == 35
    kortvelyesi_rows = {}
    for match in re.finditer(r"(?m)^([KA])(\d+)\n(\d+\.\d+)\n(\d+\.\d+)\n(\d+\.\d+)\n(\d+\.\d+)\n", kortvelyesi[2].get_text()):
        index = int(match[2]) + (19 if match[1] == "A" else 0)
        kortvelyesi_rows[index] = float(match[4])
    assert len(kortvelyesi_rows) == 35
    consistency = []
    for index, source_row in sorted(safa_rows.items()):
        values = source_row["values"]
        consistency.append({"compound_row": index, "safa_compound": source_row["name"],
                            "kortvelyesi_2001_HP50_at_50C": kortvelyesi_rows[index],
                            "safa_B1_labeled_HP50_50C": values[4], "safa_B2_labeled_HP50_70C": values[5],
                            "safa_B2_equals_kortvelyesi_HP50_50C": values[5] == kortvelyesi_rows[index],
                            "safa_A3_equals_A4": values[2] == values[3],
                            "interpretation": "Published-source consistency concern; not an applied correction or proof of experimental error"})
    assert all(r["safa_B2_equals_kortvelyesi_HP50_50C"] and r["safa_A3_equals_A4"] for r in consistency)
    write_csv(out / "published_source_consistency_checks.csv", consistency)
    pdf_checks, metadata_evidence = [], []
    for row in retained:
        doi = row["audit_source_doi"]
        if doi == safa_doi:
            source_index = int(float(row["No."])) - 460
            compound_index, block = source_index % 35 + 1, source_index // 35
            assert 0 <= block < 4
            value = safa_rows[compound_index]["values"][4 + block]
            pdf_checks.append({"raw_no": row["No."], "source": "Safa 2023", "pdf_page": 3, "printed_page": 407, "table": 1,
                               "source_compound_row": compound_index, "source_column": f"B{block + 1}", "raw_ri": row["audit_ri_value"], "source_ri": value,
                               "match": math.isclose(value, row["audit_ri_value"], abs_tol=1e-10), "verification_scope": "Transcription against published header; underlying experimental validity not established"})
        elif doi == ruther_doi:
            source_index = int(float(row["No."]))
            value = ruther_rows[source_index]["value"]
            pdf_checks.append({"raw_no": row["No."], "source": "Ruther 2000", "pdf_page": 4, "printed_page": 316, "table": 1,
                               "source_compound_row": source_index, "source_column": "DB-1701", "raw_ri": row["audit_ri_value"], "source_ri": value,
                               "match": math.isclose(value, row["audit_ri_value"], abs_tol=1e-10), "verification_scope": "RI cell and Table1 phase/RI definition"})
            metadata_evidence.append({"raw_no": row["No."], "original_temperature_program": row["temperature_program"], "original_column_dims": row["column_dims"],
                                      "verified_table1_start_C": 40, "verified_table1_length_m": 30, "verified_table1_diameter_mm": .32, "verified_table1_film_um": .25,
                                      "verified_table1_ramp_C_per_min": 3, "verified_table1_end_C": 260,
                                      "table1_footnote_c_hold_min": 4, "methods_section_2_3_hold_min": 3,
                                      "hold_duration_resolution": "Unresolved internal source discrepancy; no single corrected value assigned",
                                      "source_evidence": "Ruther PDF p4 Table1 footnote c; p3 section2.3", "original_metadata_changed": False})
    assert len(pdf_checks) == 175 and all(r["match"] for r in pdf_checks)
    write_csv(out / "source_pdf_cell_checks.csv", pdf_checks)
    write_csv(out / "ruther_metadata_evidence_sidecar.csv", metadata_evidence)
    images = out / "source_check_images"
    images.mkdir(exist_ok=True)
    safa[2].get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7), alpha=False).save(str(images / "safa_table1_page3.png"))
    ruther[3].get_pixmap(matrix=pymupdf.Matrix(1.7, 1.7), alpha=False).save(str(images / "ruther_table1_page4.png"))
    write_csv(out / "nist_merge_identity_verification.csv", [
        {"inchi": inchi, "already_in_nist": inchi in shared_inchis,
         "paper_aligned_smiles": model_map[inchi]["smiles"],
         "nist_smiles": nist_map.get(inchi, {}).get("smiles", ""),
         "in_combined_matrix": inchi in combined_map}
        for inchi in sorted(model_map)
    ])
    summary = {"status": "PASS_WITH_SOURCE_METADATA_QUALIFICATIONS", "raw_physical_rows": len(raw), "substantive_records": 598,
               "retained_observations": len(retained), "molecules": len(model), "labels": len(target_rows), "endpoint_summary": endpoint_summary,
               "compiled_studies": len(raw_dois), "retained_studies": sum(r["retained_observations"] > 0 for r in source_counts),
               "repeated_exact_key_rows_retained": 135, "exact_key_groups_with_repeats": sum(n > 1 for n in exact_counts.values()),
               "exact_repeat_rows_removed": 0, "model_target_values_verified": 132, "combined_matrix_target_values_verified": 132,
               "nist_molecules": 45706, "midpolar_already_in_nist": 119, "midpolar_new_to_nist": 12, "combined_union_molecules": 45718,
               "ruther_ri_cells_verified": 35, "safa_ri_cells_verified_against_published_headers": 140,
               "safa_B2_matches_kortvelyesi_HP50_50C_cells": 35, "safa_A3_A4_identical_cells": 35,
               "source_metadata_issues": ["Ruther condition starts/column lengths increment by row although Table1 states common conditions", "Ruther section2.3 gives3min initialhold; Table1footnote gives4min", "Safa Table1 published B1-B4 transcription verified, but B1/B2 pattern conflicts with other reused 50C source values; upstream experiment check unresolved"],
               "independent_replicate_precision_claim_supported": False, "group_feasibility": feasibility,
               "fresh_rdkit_validation_performed": False, "rdkit_basis": "Historical failure/exclusion audits and exact identity/SMILES/model-target linkage; no recanonicalization",
               "datasets_modified": False, "training_or_job_changes": False}
    write_json(out / "audit_summary.json", summary)
    manifest = {"generated_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version, "pymupdf": pymupdf.version[0],
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "input_files": input_manifest,
                "output_root": str(out), "writes_outside_output_root": False,
                "inputs_unchanged_after_run": all(hashlib.sha256(Path(r["path"]).read_bytes()).hexdigest() == r["sha256"] for r in input_manifest)}
    assert manifest["inputs_unchanged_after_run"]
    write_json(out / "input_hash_manifest.json", manifest)
    readme = """Midpolar R1C2 audit (historical paper-aligned data)

Run: python -X utf8 audit_midpolar.py
All writes are restricted to this audit directory. Source CSVs, notebooks, model targets, PDFs and jobs are unchanged.

The script reconstructs the historical filter, identity and aggregation chain: 719 physical CSV rows minus 121 blank padding rows = 598 substantive observations; 244 RI/temperature-pair exclusions leave 354; 17 unresolved structure observations leave 337. Arithmetic means yield 132 labels (78 MP-K, 54 MP-VDK) on 131 molecules. All 132 means equal both the paper-aligned midpolar targets and the combined 45,718-molecule model matrix. NIST overlap is independently checked: 119 shared molecules and 12 additions to 45,706 NIST molecules. Zero RDKit/unsupported-atom exclusions are verified from historical audits, not a fresh RDKit rerun.

retained_observation_target_provenance.csv preserves every original raw metadata field and adds audit_* columns and quality flags. Repeated exact-key values were not removed historically; 135 rows participate in repeat groups. Literature-derived entries are not independent new experiments. target_measurement_variation.csv and endpoint_variation_summary.csv describe dispersion among curated values, conditions and sources, NOT independent replicate precision or calibrated measurement error.

source_pdf_cell_checks.csv verifies 35 Ruther DB-1701 RI cells and 140 Safa B1-B4 RI cells against the local published Table 1s. Images are available for visual review. These checks establish faithful transcription against the published headers, not experimental validity of every published value. published_source_consistency_checks.csv records that all 35 Safa B2 values (labeled HP-50 at 70 C) equal the Körtvélyesi 2001 HP-50 values at 50 C, and all Safa A3/A4 pairs are identical. These patterns raise an upstream source consistency concern, not proof of a curation copying error. Upstream experimental data requires review before interpreting large K dispersion; no correction was applied.

Ruther condition metadata show rowwise increment patterns. Source Table 1 states 30 m, 0.32 mm, 0.25 um, 40 C start, 3 C/min and 260 C end. Its Table 1 footnote says a 4 min initial hold; section 2.3 says 3 min. ruther_metadata_evidence_sidecar.csv records both statements, without applying corrections or assigning a single hold. Original condition strings remain unchanged and flagged.

Strict source/column grouping must keep all sources of a molecule together. The retained midpolar graph has 3 source-molecule components and 2 column-molecule components, insufficient for a complete fivefold evaluation of both midpolar endpoints with all labels retained. Limited source/column holdouts with appropriate subset restrictions are not ruled out. These provenance diagnostics are not a substitute for predictive grouped validation.

Do not claim Concern 2 fully addressed on the basis of this audit alone: source-condition quality review and the interpretation/feasibility of grouped predictive analyses remain separate decisions. No alternative aggregation was substituted into the trained matrix.
"""
    (out / "README.txt").write_text(readme, encoding="utf-8")
    print(json.dumps({"status": summary["status"], "retained_observations": 337, "labels": 132, "molecules": 131, "pdf_cells_verified": 175,
                      "inputs_unchanged": manifest["inputs_unchanged_after_run"], "source_components": feasibility["source"]["connected_components"],
                      "column_components": feasibility["column"]["connected_components"], "output_dir": str(out)}, indent=2))


if __name__ == "__main__":
    main()
