"""Reproduce the historical NIST selection and export a CPU-only provenance audit.

Run with the project's RDKit environment, e.g.:
  C:\\Users\\nang\\anaconda3\\envs\\DL\\python.exe audit_nist.py

Inputs are read-only. All outputs go beside this script. No notebook execution,
network access, model training, or changes to the historical dataset occur.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
import json
import platform
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\nang\PredictRI")
OUT = Path(__file__).resolve().parent
TASKS = ["NP-KV", "SP-KV", "P-KV", "NP-VAN", "SP-VAN", "P-VAN"]
DISPLAY = {t: t.replace("SP-", "SNP-") for t in TASKS}
EXPECTED_COUNTS = {"NP-KV": 11049, "SP-KV": 406, "P-KV": 3569,
                   "NP-VAN": 6294, "SP-VAN": 32068, "P-VAN": 3434}
INPUTS = {
    "notebook": ROOT / "6tasks_DataPreprocessing/nist_mulit_ri_preprocessing_notebook.ipynb",
    "checkpoint": ROOT / "6tasks_DataPreprocessing/checkpoint_ri_129005_fixed.csv",
    "html_records": ROOT / "6tasks_DataPreprocessing/html_ri_records.csv",
    "final_dataset": ROOT / "6tasks_DataPreprocessing/multi_task_6RI_dataset_final_with_smiles_groups.csv",
    "trained_reference": ROOT / "6tasks_Dataset_Characterization/Multi-Task-TRAIN.csv",
    "rebuild_helper": ROOT / "PAGTN_server_update/rebuild_nist_6task_45706_20260828.py",
    "rebuild_audit": ROOT / "PAGTN_server_update/NIST_6TASK_REBUILD_AUDIT_20260828.json",
    "instructions": ROOT / "AGENTS.md",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                      allow_nan=False) + "\n", encoding="utf-8")


def write_csv(name, data):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    compression = {"method": "gzip", "mtime": 0} if name.endswith(".gz") else None
    data.to_csv(OUT / name, index=False, encoding="utf-8", compression=compression)


def log(message):
    print(message, flush=True)


def clean_inchi(value):
    if pd.isna(value):
        return pd.NA
    value = re.sub(r"\s*Copy\s*$", "", str(value).strip()).strip()
    match = re.search(r"(InChI=.*)", value)
    value = match.group(1).strip() if match else value
    return value if value and value.lower() != "nan" else pd.NA


def ri_type(heading):
    h = str(heading).lower()
    if "kovats" in h or "kov\u00e1ts" in h:
        return "kovats"
    if "van den dool" in h or "kratz" in h:
        return "van"
    return "lee" if "lee" in h else "unknown"


def phase(heading):
    # Preserve historical precedence: broad nonpolar test comes first.
    h = str(heading).lower()
    if "non-polar" in h or "nonpolar" in h:
        return "non_polar"
    if any(x in h for x in ["semi-nonpolar", "semi nonpolar", "semi non polar", "seminonpolar"]):
        return "semi_nonpolar"
    return "polar" if "polar" in h else "unknown"


def temp_mode(heading):
    h = str(heading).lower()
    if "isothermal" in h:
        return "isothermal"
    return "ramp" if "temperature ramp" in h or "ramp" in h else "unknown"


def normalize_label(value):
    if pd.isna(value) or not str(value).strip():
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(value))).strip().casefold()


def convert(inchi):
    try:
        mol = Chem.MolFromInchi(str(inchi), sanitize=True)
        if mol is None:
            return None, set()
        smiles = Chem.MolToSmiles(mol, canonical=True)
        # Historical atom rule reparses the canonical SMILES.
        parsed = Chem.MolFromSmiles(smiles)
        atoms = {a.GetSymbol() for a in parsed.GetAtoms() if a.GetSymbol() != "H"}
        return smiles, atoms
    except Exception:
        return None, set()


def count_state(frame):
    valid = frame["inchi"].notna()
    return {"records": int(len(frame)),
            "molecules_with_nonmissing_cleaned_inchi": int(frame.loc[valid, "inchi"].nunique()),
            "targets": int(frame.loc[valid & frame["endpoint"].notna(), ["inchi", "endpoint"]].drop_duplicates().shape[0])}


def metadata_coverage(frames):
    rows = []
    fields = ["source_file", "Reference", "Active phase", "Column type", "Temperature (C)",
              "Comment", "compound_name", "raw_inchi", "inchikey", "cas", "formula",
              "molecular_weight", "other_names", "ri_heading"]
    for stage, frame in frames.items():
        for scope, sub in [("ALL", frame)] + ([(DISPLAY[t], frame[frame.endpoint.eq(t)]) for t in TASKS]
                                                if stage == "retained" else []):
            for field in fields:
                values = sub[field].astype("string")
                present = values.notna() & values.str.strip().ne("").fillna(False)
                rows.append({"stage": stage, "endpoint_display": scope, "field": field,
                             "records": len(sub), "nonmissing_records": int(present.sum()),
                             "missing_records": int((~present).sum()),
                             "coverage_fraction": float(present.mean()) if len(sub) else None,
                             "unique_nonempty_values": int(values[present].nunique())})
    return rows


class DSU:
    def __init__(self, n):
        self.p = list(range(n))
        self.sz = [1] * n

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.sz[a] < self.sz[b]:
            a, b = b, a
        self.p[b] = a
        self.sz[a] += self.sz[b]


def component_audit(retained, molecules, targets, keys, name, tie_smiles=True, export=True):
    """Union every member of each known source/phase, with whole molecules tied.

    Missing metadata is never silently joined as a shared source. The resulting
    constraint is source-disjoint for *recorded normalized labels*; hidden links
    under missing/ambiguous metadata cannot be certified.
    """
    mols = molecules.sort_values("inchi").reset_index(drop=True)
    index = {x: i for i, x in enumerate(mols.inchi)}
    dsu = DSU(len(mols))
    if tie_smiles:
        for ids in mols.groupby("canonical_smiles", sort=False).groups.values():
            ids = list(ids)
            for i in ids[1:]:
                dsu.union(ids[0], i)
    edges = {}
    for key in keys:
        pairs = retained.loc[retained[key].ne(""), ["inchi", key]].drop_duplicates()
        for label, group in pairs.groupby(key, sort=True):
            ids = [index[x] for x in group.inchi]
            for i in ids[1:]:
                dsu.union(ids[0], i)
            edges[(key, label)] = ids
    roots = [dsu.find(i) for i in range(len(mols))]
    root_members = {}
    for i, root in enumerate(roots):
        root_members.setdefault(root, []).append(i)
    sorted_components = sorted(root_members.values(), key=lambda ids: (-len(ids), mols.inchi.iloc[ids[0]]))
    ids_by_index = {}
    for rank, indices in enumerate(sorted_components, 1):
        for i in indices:
            ids_by_index[i] = f"{name}_{rank:06d}"
    mols["component_id"] = [ids_by_index[i] for i in range(len(mols))]
    assignment = dict(zip(mols.inchi, mols.component_id))
    target_components = targets.assign(component_id=targets.inchi.map(assignment))
    coverage = target_components.groupby(["component_id", "endpoint"]).size().unstack(fill_value=0)
    molecule_counts = mols.groupby("component_id").size()
    record_counts = retained.assign(component_id=retained.inchi.map(assignment)).groupby("component_id").size()
    rows = []
    for cid, n in molecule_counts.items():
        row = {"component_id": cid, "molecules": int(n), "molecule_fraction": float(n / len(mols)),
               "targets": int(coverage.loc[cid].sum()), "retained_records": int(record_counts[cid])}
        for task in TASKS:
            row[DISPLAY[task] + "_targets"] = int(coverage.loc[cid].get(task, 0))
        rows.append(row)
    comp = pd.DataFrame(rows).sort_values(["molecules", "component_id"], ascending=[False, True])
    groups = []
    for (key, label), ids in edges.items():
        cid = ids_by_index[ids[0]]
        assert len({ids_by_index[i] for i in ids}) == 1
        n = len(ids)
        groups.append({"metadata_field": key, "normalized_label": label, "source_or_phase_molecules": n,
                       "required_whole_component_holdout_molecules": int(molecule_counts[cid]),
                       "component_id": cid,
                       "target_group_fraction_of_component": float(n / molecule_counts[cid])})
    if tie_smiles:
        assert mols.groupby("canonical_smiles").component_id.nunique().max() == 1
    if export:
        write_csv(f"{name}_molecule_component_assignment.csv.gz", mols[["inchi", "canonical_smiles", "component_id"]])
        write_csv(f"{name}_components.csv", comp)
        write_csv(f"{name}_group_holdout_closures.csv", groups)
    largest = int(comp.molecules.iloc[0])
    return {"scheme": name, "key_fields": keys, "tied_inchi_molecule_all_endpoints": True,
            "tied_identical_canonical_smiles": tie_smiles,
            "components": len(comp), "largest_component_molecules": largest,
            "largest_component_fraction": float(largest / len(mols)),
            "molecules_outside_largest_component": len(mols) - largest,
            "non_singleton_components": int(comp.molecules.gt(1).sum()),
            "singleton_components": int(comp.molecules.eq(1).sum()),
            "known_groups": len(groups), "all_known_group_members_in_one_component_verified": True,
            "interpretation": "Any split made from complete components preserves all recorded source/phase memberships and molecule identities. Large components constrain balanced broad splits; they do not establish that every targeted holdout is impossible.",
            "missing_metadata_note": "Unknown source/phase metadata is not a shared group; disjointness cannot be certified for unobserved or aliased labels."}


def verify_reference(molecules, targets, path):
    ref = pd.read_csv(path)
    assert not ref.inchi.duplicated().any(), f"Duplicate InChI in {path}"
    assert set(ref.inchi) == set(molecules.inchi), f"Molecule membership mismatch in {path}"
    merged = targets.merge(ref[["inchi"] + [t + "_value" for t in TASKS]], on="inchi", validate="many_to_one")
    deltas = []
    for task in TASKS:
        sub = merged[merged.endpoint.eq(task)]
        expected_n = int(ref[task + "_value"].notna().sum())
        assert len(sub) == expected_n
        expected_mask = ref[task + "_value"].notna().astype(int)
        assert ref[task].eq(expected_mask).all()
        a, b = sub["ri_mean"].to_numpy(), sub[task + "_value"].to_numpy()
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert np.allclose(a, b, rtol=0, atol=1e-9)
        deltas.append({"endpoint": task, "endpoint_display": DISPLAY[task], "labels": len(sub),
                       "max_absolute_mean_difference": float(np.max(np.abs(a-b))),
                       "means_match_absolute_tolerance_1e_minus_9": True})
    smi = molecules.merge(ref[["inchi", "smiles"]], on="inchi", validate="one_to_one")
    return {"path": str(path), "sha256": sha(path), "molecule_membership_identical": True,
            "label_masks_and_counts_identical": True, "all_target_means_reconstructed": True,
            "canonical_smiles_exact_text_match_molecules": int(smi.canonical_smiles.eq(smi.smiles).sum()),
            "target_comparisons": deltas}


def validate_export_integrity():
    """Independently read exported artifacts and check their usable relationships."""
    obs = pd.read_csv(OUT / "retained_measurement_to_target_provenance.csv.gz")
    target = pd.read_csv(OUT / "retained_target_variation_and_coverage.csv.gz")
    assert obs.measurement_id.is_unique and target.target_id.is_unique
    assert not target.duplicated(["inchi", "endpoint"]).any()
    assert obs.target_id.nunique() == len(target)
    agg = obs.groupby("target_id").ri_value.agg(["count", "mean", "std", "min", "max"])
    merged = target.merge(agg, left_on="target_id", right_index=True, validate="one_to_one")
    assert merged.n_measurements.eq(merged["count"]).all()
    for exported, recalculated in [("ri_mean", "mean"), ("ri_sample_std_ddof1", "std"), ("ri_min", "min"), ("ri_max", "max")]:
        assert np.allclose(merged[exported], merged[recalculated], atol=1e-9, rtol=0, equal_nan=True)
    assert set(obs.target_id) == set(target.target_id)
    component_checks = []
    for scheme, keys in [("strict_publication", ["publication_key"]),
                         ("strict_active_phase", ["active_phase_key"]),
                         ("strict_publication_and_phase", ["publication_key", "active_phase_key"]),
                         ("compound_page_not_publication", ["compound_page_key"])]:
        assignment = pd.read_csv(OUT / (scheme + "_molecule_component_assignment.csv.gz"))
        assert assignment.inchi.is_unique and set(assignment.inchi) == set(obs.inchi)
        assert assignment.groupby("canonical_smiles").component_id.nunique().max() == 1
        joined = obs.merge(assignment[["inchi", "component_id"]], on="inchi", validate="many_to_one")
        for key in keys:
            known = joined[joined[key].notna() & joined[key].ne("")]
            assert known.groupby(key).component_id.nunique().max() == 1
        components = pd.read_csv(OUT / (scheme + "_components.csv"))
        assert int(components.molecules.sum()) == assignment.shape[0]
        assert int(components.targets.sum()) == len(target)
        assert int(components.retained_records.sum()) == len(obs)
        component_checks.append({"scheme":scheme,"known_groups_all_members_verified":True,
                                 "identical_canonical_smiles_ties_verified":True,
                                 "component_molecule_target_record_totals_verified":True})
    return {"status":"PASS", "exported_measurements":len(obs), "exported_targets":len(target),
            "measurement_ids_unique":True,"target_ids_and_molecule_endpoint_keys_unique":True,
            "exported_target_count_mean_sample_std_min_max_reconstructed_from_exported_measurements":True,
            "numeric_absolute_tolerance":1e-9,"component_checks":component_checks}


def main():
    log("Hashing read-only inputs and extracting notebook classification evidence")
    manifest = {k: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)} for k, p in INPUTS.items()}
    nb = json.loads(INPUTS["notebook"].read_text(encoding="utf-8"))
    evidence = []
    for i in [29, 31, 33, 35, 37, 39, 41, 45, 48, 49, 63]:
        source = "".join(nb["cells"][i]["source"])
        evidence.append({"cell_index_zero_based": i, "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(), "source": source})
    write_json("notebook_operational_evidence.json", evidence)
    history = json.loads(INPUTS["rebuild_audit"].read_text(encoding="utf-8"))
    assert manifest["checkpoint"]["sha256"] == history["input_sha256"]
    assert manifest["trained_reference"]["sha256"] == history["reference_sha256"]

    raw = pd.read_csv(INPUTS["checkpoint"]).rename(columns={"inchi": "raw_inchi"})
    raw["record_ordinal_one_based"] = np.arange(1, len(raw) + 1)
    raw["measurement_id"] = raw.record_ordinal_one_based.map(lambda x: f"checkpoint129005fixed:{x:06d}")
    raw["inchi"] = raw.raw_inchi.map(clean_inchi)
    raw["ri_value"] = pd.to_numeric(raw["I"], errors="coerce")
    raw["ri_type_recomputed"] = raw.ri_heading.map(ri_type)
    raw["phase_from_heading"] = raw.ri_heading.map(phase)
    raw["temp_mode_recomputed"] = raw.ri_heading.map(temp_mode)
    digit5 = raw["Active phase"].astype(str).str.contains(r"(?:^|[^0-9])5(?:[^0-9]|$)", regex=True)
    raw["phase_corrected"] = raw.phase_from_heading.mask(raw.phase_from_heading.eq("non_polar") & digit5, "semi_nonpolar")
    endpoint_map = {("kovats", "non_polar", "isothermal"): "NP-KV",
                    ("kovats", "semi_nonpolar", "isothermal"): "SP-KV",
                    ("kovats", "polar", "isothermal"): "P-KV",
                    ("van", "non_polar", "ramp"): "NP-VAN",
                    ("van", "semi_nonpolar", "ramp"): "SP-VAN",
                    ("van", "polar", "ramp"): "P-VAN"}
    raw["endpoint"] = [endpoint_map.get(x) for x in zip(raw.ri_type_recomputed, raw.phase_corrected, raw.temp_mode_recomputed)]
    raw["endpoint_display"] = raw.endpoint.map(DISPLAY)
    ledger = []
    def ledger_row(stage, operation, data, before, unit="measurement_records", removed=None):
        state = count_state(data)
        after = state["records"] if unit == "measurement_records" else (state["targets"] if unit == "molecule_endpoint_targets" else state["molecules_with_nonmissing_cleaned_inchi"])
        ledger.append({"stage": stage, "operation": operation, "unit": unit,
                       "before": before, "after": after, "removed": before-after if removed is None else removed, **state})
    ledger_row("raw_extracted", "Read complete repaired checkpoint; no row deduplication", raw, len(raw))
    ranged = raw[raw.ri_value.between(200, 4000, inclusive="both")].copy()
    ledger_row("inclusive_ri_range", "Numeric RI, inclusive 200 <= RI <= 4000", ranged, len(raw))
    selected = ranged[ranged.endpoint.notna()].copy()
    ledger_row("six_endpoint_temperature_selection", "Kovats + isothermal OR Van den Dool and Kratz + ramp, with assigned NP/SNP/P class", selected, len(ranged))
    identified = selected[selected.inchi.notna()].copy()
    ledger_row("clean_nonmissing_inchi", "Strip trailing Copy; retain InChI substring; exclude missing/empty InChI", identified, len(selected))
    before_targets = identified[["inchi", "endpoint"]].drop_duplicates().shape[0]
    ledger_row("aggregation", "Unweighted arithmetic mean of every retained record by cleaned InChI and endpoint; no study weighting or deduplication", identified, before_targets, "molecule_endpoint_targets", 0)

    log(f"Classified {len(raw):,} raw records; converting {identified.inchi.nunique():,} InChI molecules on CPU")
    molecules = pd.DataFrame({"inchi": sorted(identified.inchi.unique())})
    conversions = [convert(x) for x in molecules.inchi]
    molecules["canonical_smiles"] = [x[0] for x in conversions]
    molecules["heavy_atom_set"] = [x[1] for x in conversions]
    molecules["valid_inchi_to_smiles"] = molecules.canonical_smiles.notna()
    atoms = Counter()
    for aset in molecules.loc[molecules.valid_inchi_to_smiles, "heavy_atom_set"]:
        atoms.update(aset)
    frequent = {atom for atom, n in atoms.items() if n >= 50}
    molecules["passes_rare_heavy_atom_rule"] = molecules.heavy_atom_set.map(lambda x: x.issubset(frequent))
    molecules["retained"] = molecules.valid_inchi_to_smiles & molecules.passes_rare_heavy_atom_rule
    molecules["rejection_reason"] = np.select([~molecules.valid_inchi_to_smiles, ~molecules.passes_rare_heavy_atom_rule],
                                               ["invalid_inchi_to_smiles", "heavy_atom_type_present_in_fewer_than_50_molecules"], default="retained")
    write_csv("molecule_filter_decisions.csv.gz", molecules.drop(columns="heavy_atom_set"))
    write_csv("heavy_atom_frequency_before_filter.csv", [{"element": a, "molecules": n, "retained_element": a in frequent} for a,n in sorted(atoms.items(), key=lambda x: (-x[1], x[0]))])
    valid = identified[identified.inchi.isin(molecules.loc[molecules.valid_inchi_to_smiles, "inchi"])].copy()
    ledger_row("valid_canonical_smiles", "RDKit sanitized InChI-to-canonical-SMILES conversion", valid, len(molecules), "molecules")
    kept_mols = molecules[molecules.retained].copy()
    retained = identified[identified.inchi.isin(kept_mols.inchi)].copy()
    ledger_row("frequent_heavy_atom_types", "Retain only molecules whose heavy elements each occur in >=50 valid molecules", retained, int(molecules.valid_inchi_to_smiles.sum()), "molecules")
    write_csv("sequential_filter_ledger.csv", ledger)

    for field, key in [("Reference", "publication_key"), ("Active phase", "active_phase_key"), ("source_file", "compound_page_key")]:
        retained[key] = retained[field].map(normalize_label)
    target_rows = []
    for (inchi, endpoint), group in retained.groupby(["inchi", "endpoint"], sort=True):
        values = group.ri_value
        pubs = sorted(set(group.publication_key) - {""})
        phases = sorted(set(group.active_phase_key) - {""})
        pages = sorted(set(group.compound_page_key) - {""})
        target_rows.append({"inchi": inchi, "endpoint": endpoint, "endpoint_display": DISPLAY[endpoint],
                            "ri_mean": float(values.mean()), "n_measurements": len(values),
                            "ri_sample_std_ddof1": float(values.std(ddof=1)) if len(values)>1 else np.nan,
                            "ri_min": float(values.min()), "ri_max": float(values.max()),
                            "ri_range": float(values.max()-values.min()),
                            "n_publications_known": len(pubs), "n_active_phases_known": len(phases),
                            "n_compound_pages": len(pages),
                            "n_records_missing_publication": int(group.publication_key.eq("").sum()),
                            "n_records_missing_active_phase": int(group.active_phase_key.eq("").sum()),
                            "publications_normalized_json": json.dumps(pubs, ensure_ascii=False),
                            "active_phases_normalized_json": json.dumps(phases, ensure_ascii=False),
                            "compound_pages_json": json.dumps(pages, ensure_ascii=False)})
    targets = pd.DataFrame(target_rows)
    targets["endpoint_sort"] = targets.endpoint.map({t:i for i,t in enumerate(TASKS)})
    targets = targets.sort_values(["endpoint_sort", "inchi"]).drop(columns="endpoint_sort").reset_index(drop=True)
    targets.insert(0, "target_id", [f"nist_target_{i:06d}" for i in range(1,len(targets)+1)])
    targets["aggregation"] = "unweighted arithmetic mean; no record deduplication"
    log("Verifying reconstructed means and label masks against the unchanged final and trained-reference CSV files")
    comparisons = {key: verify_reference(kept_mols, targets, INPUTS[key]) for key in ["final_dataset", "trained_reference"]}
    actual_counts = targets.groupby("endpoint").size().to_dict()
    assert actual_counts == EXPECTED_COUNTS
    assert len(kept_mols) == 45706 and len(targets) == 56820 and len(retained) == 146503
    assert len(molecules) == 45782 and int((~molecules.valid_inchi_to_smiles).sum()) == 7
    assert int((molecules.valid_inchi_to_smiles & ~molecules.passes_rare_heavy_atom_rule).sum()) == 69
    write_csv("retained_target_variation_and_coverage.csv.gz", targets)
    provenance = retained.merge(targets[["target_id", "inchi", "endpoint", "ri_mean", "n_measurements"]], on=["inchi", "endpoint"], validate="many_to_one")
    provenance = provenance.sort_values("record_ordinal_one_based")
    prov_cols = ["measurement_id", "record_ordinal_one_based", "target_id", "inchi", "endpoint", "endpoint_display", "ri_value", "ri_mean", "n_measurements",
                 "source_file", "compound_page_key", "Reference", "publication_key", "Active phase", "active_phase_key", "ri_heading", "phase_from_heading", "phase_corrected",
                 "ri_type_recomputed", "temp_mode_recomputed", "Column type", "Temperature (C)", "Comment", "compound_name", "raw_inchi", "inchikey", "cas"]
    write_csv("retained_measurement_to_target_provenance.csv.gz", provenance[prov_cols])

    heterogeneity = []
    for task in TASKS:
        sub = targets[targets.endpoint.eq(task)]
        repeat = sub[sub.n_measurements.gt(1)]
        record_sub = retained[retained.endpoint.eq(task)]
        row = {"endpoint": task, "endpoint_display": DISPLAY[task], "molecules_and_targets": len(sub),
               "retained_measurements": int(sub.n_measurements.sum()), "repeat_targets_n_gt_1": len(repeat),
               "repeat_target_fraction": len(repeat)/len(sub), "singleton_targets": int(sub.n_measurements.eq(1).sum()),
               "measurement_count_median": float(sub.n_measurements.median()), "measurement_count_max": int(sub.n_measurements.max()),
               "multiple_known_publications_targets": int(sub.n_publications_known.gt(1).sum()),
               "multiple_known_active_phases_targets": int(sub.n_active_phases_known.gt(1).sum()),
               "known_publication_labels": int(record_sub.loc[record_sub.publication_key.ne(""), "publication_key"].nunique()),
               "known_active_phase_labels": int(record_sub.loc[record_sub.active_phase_key.ne(""), "active_phase_key"].nunique()),
               "target_mean_ri_mean": float(sub.ri_mean.mean()), "target_mean_ri_sample_std": float(sub.ri_mean.std(ddof=1))}
        for stat in ["ri_sample_std_ddof1", "ri_range"]:
            for q, suffix in [(0.25,"q25"),(0.5,"median"),(0.75,"q75"),(0.9,"q90"),(0.95,"q95"),(1,"max")]:
                row[f"repeat_target_{stat}_{suffix}"] = float(repeat[stat].quantile(q))
        heterogeneity.append(row)
    write_csv("six_endpoint_heterogeneity_summary.csv", heterogeneity)
    write_csv("metadata_quality_coverage.csv", metadata_coverage({"raw":raw,"after_ri_range":ranged,"six_endpoints_before_inchi":selected,"identified_before_chemistry":identified,"retained":retained}))
    write_csv("raw_heading_classification_counts.csv", raw.groupby(["ri_heading", "ri_type_recomputed", "phase_from_heading", "phase_corrected", "temp_mode_recomputed", "endpoint_display"], dropna=False).size().rename("raw_records").reset_index())
    write_csv("active_phase_operational_classification_counts.csv", ranged.groupby(["Active phase", "phase_from_heading", "phase_corrected", "endpoint_display"], dropna=False).size().rename("in_range_records").reset_index())
    rejected = raw[["measurement_id", "record_ordinal_one_based", "source_file", "raw_inchi", "inchi", "ri_heading", "Active phase", "ri_value", "endpoint", "endpoint_display"]].copy()
    reason_by_inchi = dict(zip(molecules.inchi, molecules.rejection_reason))
    rejected["selection_outcome"] = np.select([~raw.ri_value.between(200,4000), raw.endpoint.isna(), raw.inchi.isna()],
                                              ["missing_nonnumeric_or_outside_200_4000", "excluded_ri_system_temperature_combination", "missing_cleaned_inchi"], default="chemistry_stage")
    chem_mask = rejected.selection_outcome.eq("chemistry_stage")
    rejected.loc[chem_mask,"selection_outcome"] = rejected.loc[chem_mask,"inchi"].map(reason_by_inchi)
    write_csv("all_extracted_measurement_selection_decisions.csv.gz", rejected)

    rules = [
        {"order":1,"rule":"Input","operational_definition":"Complete repaired checkpoint_ri_129005_fixed.csv, 367066 extracted measurements. No row deduplication."},
        {"order":2,"rule":"RI numeric/range","operational_definition":"pandas numeric coercion, then inclusive [200,4000]; missing/nonnumeric excluded."},
        {"order":3,"rule":"RI system","operational_definition":"Lowercase heading; Kovats/kovats or accented Kovats -> kovats; van den dool or kratz -> van; Lee and all other systems excluded from six tasks."},
        {"order":4,"rule":"Heading phase precedence","operational_definition":"First test non-polar or nonpolar, then semi variants, then polar. Preserve historical broad-string precedence; explicit semi-nonpolar headings would be caught by first broad test. Actual input headings contain only non-polar/polar."},
        {"order":5,"rule":"SNP reassignment","operational_definition":"For heading-derived non_polar only, Active phase matching (^|[^0-9])5([^0-9]|$) becomes semi_nonpolar. This operational string rule is not a validated phenyl percentage or chemical phase taxonomy; e.g. DB-5 and VF-5MS match, DB-50 does not. Internal SP -> display SNP."},
        {"order":6,"rule":"Temperature mode","operational_definition":"Heading isothermal -> isothermal; else any ramp substring -> ramp; otherwise unknown. No numerical temperature or ramp-rate restriction."},
        {"order":7,"rule":"Six endpoints","operational_definition":"Only Kovats/isothermal and Van den Dool and Kratz/ramp for NP,SNP,P. Custom programs, Kovats ramps, normal-alkane RI, Lee RI, and other combinations excluded. No MP endpoint in this source."},
        {"order":8,"rule":"Identity cleanup","operational_definition":"Strip trailing HTML Copy label and any prefix before InChI=. Exclude missing/empty/literal nan. Retain exact cleaned full InChI as historical averaging key."},
        {"order":9,"rule":"Averaging","operational_definition":"Group cleaned InChI x endpoint; unweighted arithmetic mean of all rows, including repeated rows from the same publication/phase; sample SD ddof=1, undefined for singleton. SD is cross-record dispersion, not a pure instrument repeatability or standard error estimate."},
        {"order":10,"rule":"SMILES validity","operational_definition":"RDKit sanitized InChI parse then canonical SMILES, remove 7 invalid molecules and all associated records/targets."},
        {"order":11,"rule":"Rare heavy elements","operational_definition":"Count unique molecule presence of each non-H element after valid SMILES. Keep molecule only if all its heavy elements occur in >=50 valid molecules; remove 69 molecules and associated records/targets."},
        {"order":12,"rule":"Publication vs page","operational_definition":"Reference is a recorded citation label; source_file is a NIST compound HTML page, not a publication. Keep raw fields separately. Reference/phase grouping uses NFKC plus whitespace collapse plus casefold, no invented bibliographic IDs or phase chemistry equivalence."},
        {"order":13,"rule":"Strict split components","operational_definition":"Tie every endpoint/record of each InChI molecule, additionally tie identical canonical SMILES; union ALL molecule members of every known publication/phase label. Whole-component splits prevent recorded source and identity leakage. Missing labels do not certify absence of hidden shared sources."},
    ]
    write_csv("operational_classification_rules.csv", rules)
    log("Computing strict all-member source/phase components; every molecule's endpoints stay together")
    feasibility = []
    for keys,name in [(["publication_key"],"strict_publication"),(["active_phase_key"],"strict_active_phase"),(["publication_key","active_phase_key"],"strict_publication_and_phase"),(["compound_page_key"],"compound_page_not_publication")]:
        feasibility.append(component_audit(retained,kept_mols,targets,keys,name))
    # Explicit legacy counts permit comparison without weakening primary identity ties.
    legacy = [component_audit(retained,kept_mols,targets,["publication_key"],"inchi_only_publication_diagnostic",False,False),
              component_audit(retained,kept_mols,targets,["active_phase_key"],"inchi_only_phase_diagnostic",False,False)]
    write_json("source_phase_component_feasibility.json", {"strict_schemes":feasibility,"historical_inchi_only_diagnostics":legacy,
               "source_specific_holdouts":"See each group_holdout_closures.csv: holding out a named group under zero recorded-source overlap and tied identities requires assigning its entire connected component to the same partition. Smaller components remain available. No claim is made that all targeted holdouts are impossible.",
               "scope":"Feasibility audit only. No performance evaluation, new split used for training, or source-specific predictive conclusions are produced."})

    log("Reading compressed exports back and checking target aggregates and all-member component integrity")
    write_json("export_integrity_checks.json", validate_export_integrity())

    final_hashes = {k:sha(p) for k,p in INPUTS.items()}
    assert all(final_hashes[k] == manifest[k]["sha256"] for k in INPUTS), "A read-only input changed during audit"
    summary = {"status":"PASS", "cpu_only":True,"network_used":False,"notebook_executed":False,
               "input_files_unchanged_during_audit":True, "checkpoint_matches_historical_input_hash":True,
               "trained_reference_matches_historical_reference_hash":True,
               "raw_records":len(raw),"numeric_records":int(raw.ri_value.notna().sum()),"in_range_records":len(ranged),
               "range_filter_removed":len(raw)-len(ranged),"six_endpoint_selected_records":len(selected),"identified_records_before_chemistry":len(identified),
               "molecule_endpoint_targets_before_chemistry":before_targets,"molecules_before_chemistry":len(molecules),
               "invalid_molecules_removed":int((~molecules.valid_inchi_to_smiles).sum()),
               "rare_heavy_atom_molecules_removed":int((molecules.valid_inchi_to_smiles & ~molecules.passes_rare_heavy_atom_rule).sum()),
               "final_molecules":len(kept_mols),"final_targets":len(targets),"final_measurements":len(retained),
               "repeat_targets":int(targets.n_measurements.gt(1).sum()),"counts_internal":actual_counts,
               "repeat_target_sample_sd_medians_display_order":{DISPLAY[t]:float(targets.loc[targets.endpoint.eq(t)&targets.n_measurements.gt(1),"ri_sample_std_ddof1"].median()) for t in TASKS},
               "identical_canonical_smiles_inchi_duplicates":int(kept_mols.canonical_smiles.duplicated().sum()),
               "reference_comparisons":comparisons,"strict_components":feasibility,
               "limitations":["Starts from existing extracted CSV; original HTML extraction was not rerun or independently validated.",
                  "Recorded Reference is a citation label, not a globally unique resolved publication identifier. Aliases, incomplete references, or label collisions may affect grouping.",
                  "Active phase labels are operational vendor strings; normalization does not establish chemical equivalence or matched column dimensions, flow, carrier gas, film thickness, setpoint, or ramp conditions.",
                  "SD combines publication, stationary phase, temperature, experimental-condition and possible extraction variation. It does not isolate any causal contribution and is undefined for singleton targets.",
                  "Repeated records were preserved exactly as historical averaging; possible duplicate reporting or nonindependent observations are not deduplicated.",
                  "Chemical identity uses historical cleaned full InChI plus exact canonical-SMILES ties for the split diagnostic; no salt/tautomer/constitution-only identity collapse was invented.",
                  "Missing metadata prevents certifying true publication/phase disjointness beyond recorded normalized labels.",
                  "Largest-component constraints do not prove every targeted source/phase holdout impossible; exported group closures allow individual design assessment.",
                  "This audit does not estimate source-specific performance or validate generalization to matched temperature programs/physical stationary-phase compositions."]}
    write_json("nist_audit_summary.json", summary)
    write_json("input_hash_manifest.json", {"inputs":manifest,"audit_script":{"path":str(Path(__file__).resolve()),"sha256":sha(Path(__file__))},
               "runtime":{"python":sys.version,"python_executable":sys.executable,"platform":platform.platform(),"pandas":pd.__version__,"numpy":np.__version__,"rdkit":rdkit.__version__},
               "input_hashes_after_audit":final_hashes,"determinism":"Stable row sorting; no random sampling; gzip mtime=0; no network; CPU RDKit/pandas/numpy.",
               "reproduce_command":f'& "{sys.executable}" "{Path(__file__).resolve()}"'})
    readme = "\n".join([
        "NIST provenance/filter/variation audit (CPU-only, read-only historical inputs)",
        "",
        "Reproduce in PowerShell:",
        f'& "{sys.executable}" "{Path(__file__).resolve()}"',
        "",
        "Start with nist_audit_summary.json, sequential_filter_ledger.csv,",
        "six_endpoint_heterogeneity_summary.csv, and operational_classification_rules.csv.",
        "input_hash_manifest.json binds the input CSVs, notebook, historical helper/report,",
        "trained reference and audit script to SHA-256 values and software versions.",
        "output_hash_manifest.json checks the exported deliverables.",
        "",
        "retained_measurement_to_target_provenance.csv.gz contains every retained measurement.",
        "measurement_id is the repaired checkpoint's one-based CSV record ordinal with a",
        "stable prefix; it is not a physical text line number because CSV fields may span lines.",
        "target_id joins to retained_target_variation_and_coverage.csv.gz. inchi is the",
        "historical cleaned identity; raw_inchi retains the extracted value. Internal SP",
        "names are preserved in endpoint; endpoint_display maps SP to SNP by name.",
        "Reference/publication_key denotes the recorded citation label. source_file/",
        "compound_page_key denotes the NIST compound page and is NOT a publication ID.",
        "Active phase/active_phase_key preserves and normalizes the phase vendor string.",
        "The normalization is NFKC, whitespace collapse and casefold, with missing values",
        "kept unknown rather than merged into one artificial shared source.",
        "",
        "Target means use all retained rows without deduplication or source weighting.",
        "Sample SD uses ddof=1 and is missing for singleton targets. Dispersion mixes",
        "experimental settings, publications, physical phases and possible reporting",
        "variation; it does not identify a causal contribution or instrument repeatability.",
        "",
        "strict_*_molecule_component_assignment.csv.gz assigns whole molecules and all",
        "their endpoints to components, also tying identical canonical SMILES. Every",
        "recorded source/phase label's ALL molecule members are united. Whole-component",
        "splits therefore preserve recorded source and identity constraints. Missing or",
        "aliased metadata still prevents proof of true bibliographic/chemical disjointness.",
        "*_components.csv gives molecule/target/record totals and endpoint coverage.",
        "*_group_holdout_closures.csv gives the required complete component for a named",
        "source/phase holdout under those constraints; the closure may include other groups.",
        "Large components constrain balanced splits. They DO NOT prove all targeted",
        "holdouts impossible, and no predictive holdout performance is estimated here.",
        "",
        "molecule_filter_decisions.csv.gz and all_extracted_measurement_selection_decisions.csv.gz",
        "explain rejected as well as retained entries. metadata_quality_coverage.csv records",
        "field presence, not completeness of physical conditions. notebook_operational_evidence.json",
        "records relevant notebook cells without executing the notebook or reparsing HTML.",
        "export_integrity_checks.json records read-back validation of target joins, counts,",
        "means, sample SD, min/max, source/phase closures and component totals.",
        "",
        "All original input hashes were checked again after the audit and were unchanged.",
        "Only audit exports beside audit_nist.py are written; no training/jobs/network are used.",
        "",
    ])
    (OUT / "README.txt").write_text(readme, encoding="utf-8")
    outputs = [{"file":p.name,"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "output_hash_manifest.json"]
    write_json("output_hash_manifest.json", outputs)
    log(json.dumps({"status":"PASS","molecules":len(kept_mols),"targets":len(targets),"records":len(retained),"repeat_targets":summary["repeat_targets"],"sd_medians":summary["repeat_target_sample_sd_medians_display_order"],"components":[{k:s[k] for k in ["scheme","components","largest_component_molecules"]} for s in feasibility]},indent=2))


if __name__ == "__main__":
    main()
