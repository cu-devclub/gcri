"""Data, identity, and provenance checks for matched PAGTN task omissions."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

PROTOCOL = "GCRI_MATCHED_LOTO_V1"
TASKS = ("SP-KV", "NP-KV", "P-KV", "SP-VAN", "NP-VAN", "P-VAN", "MP-KV", "MP-VAN")
DISPLAY_ORDER = ("NP-KV", "SP-KV", "MP-KV", "P-KV", "NP-VAN", "SP-VAN", "MP-VAN", "P-VAN")
DISPLAY = {task: "SNP" + task[2:] if task.startswith("SP-") else task for task in TASKS}
SEEDS = (72, 172, 272)
ARMS = ("full", "omission")
PARTS = ("train", "validation", "test")
PRIMARY_KEYS = ("inner_train_row_ids", "inner_val_row_ids", "outer_test_row_ids")
NESTED_PROTOCOL = "NESTED10_FINAL_V1"
NESTED_SCHEMA = "gcri_nested10_selected_final_v1"
DATASET_SHA256 = "b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b"
PRIMARY_SPLIT_SHA256 = "03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0"
CANDIDATE_SHA256 = "b4fe2f29ec988a086bec42b5f6da7a9e226e4a4dd44355cddd346e3aad09cad6"
DATASET_ROWS = 45718
WEIGHTS = {"equal": (1.0,) * 8, "balanced": (8.9, 1.7, 3.0, 1.0, 2.3, 3.1, 20.3, 24.4)}
TRAINING = {"batch_size": 32, "weight_decay": 0.0, "min_epochs": 50,
            "max_epochs": 200, "patience": 30, "min_delta": 0.001}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as reader:
        for chunk in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as writer:
            json.dump(payload, writer, indent=2, allow_nan=False)
            writer.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def _verify_hash(path, expected, description):
    require(sha256(path) == expected, f"{description} hash mismatch: {path}")


def package_paths():
    """The production modules and scripts in this new package."""
    root = Path(__file__).resolve().parent
    return sorted(p for p in root.iterdir()
                  if p.is_file() and p.suffix in (".py", ".sh")
                  and not p.name.startswith("test_"))


def read_label_masks(dataset):
    masks = []
    identities = set()
    with Path(dataset).open(encoding="utf-8-sig", newline="") as reader:
        for row in csv.DictReader(reader):
            inchi = row["inchi"]
            require(inchi.startswith("InChI=") and inchi not in identities,
                    "Dataset contains missing or duplicate InChI identities")
            require(bool(row["smiles"].strip()), "Dataset row lacks SMILES")
            identities.add(inchi)
            observed = []
            for task in TASKS:
                label = float(row[task])
                require(label in (0, 1), f"Nonbinary observation mask for row {len(masks)}, {task}")
                if label:
                    require(math.isfinite(float(row[task + "_value"])),
                            f"Nonfinite RI for row {len(masks)}, {task}")
                observed.append(int(label))
            require(any(observed), f"No labels at dataset row {len(masks)}")
            masks.append(tuple(observed))
    require(len(masks) == DATASET_ROWS, "Expected the frozen 45,718-row dataset")
    return masks


def _check_ids(parts, n_rows):
    seen = set()
    for part in PARTS:
        ids = parts[part]
        require(isinstance(ids, list) and bool(ids), f"Empty or malformed {part} IDs")
        require(all(type(i) is int and 0 <= i < n_rows for i in ids), f"Bad {part} row ID")
        distinct = set(ids)
        require(len(distinct) == len(ids), f"Duplicate {part} row IDs")
        require(not (seen & distinct), f"Overlapping {part} row IDs")
        seen.update(distinct)
    return seen


def load_primary_splits(path):
    split = read_json(path)
    require(split["schema"] == "gcri_pagtn_outer_test_cv_v1"
            and split["dataset_sha256"] == DATASET_SHA256
            and split["total_rows"] == DATASET_ROWS
            and tuple(split["task_order"]) == TASKS,
            "Unexpected original split identity")
    originals = []
    seen_test = set()
    require(len(split["folds"]) == 5, "Expected five outer folds")
    for index, fold in enumerate(split["folds"]):
        require(fold["fold"] == index, "Unexpected outer fold order")
        parts = {part: fold[key] for part, key in zip(PARTS, PRIMARY_KEYS)}
        require(len(_check_ids(parts, DATASET_ROWS)) == DATASET_ROWS,
                f"Original fold {index} does not cover the entire dataset")
        outer = set(parts["test"])
        require(not seen_test.intersection(outer), "Outer test folds overlap")
        seen_test.update(outer)
        originals.append(parts)
    require(len(seen_test) == DATASET_ROWS, "Outer test folds do not cover all molecules")
    return originals


def build_case(masks, original, omitted):
    """Preserve all retained labels while removing their zero-label molecules."""
    omitted_idx = TASKS.index(omitted)
    retained_indices = tuple(i for i in range(len(TASKS)) if i != omitted_idx)
    _check_ids(original, len(masks))
    parts, counts, removed = {}, {}, {}
    for part in PARTS:
        ids = []
        tally = dict.fromkeys(TASKS, 0)
        for row_id in original[part]:
            row = masks[row_id]
            if any(row[i] for i in retained_indices):
                ids.append(row_id)
                for i, task in enumerate(TASKS):
                    tally[task] += row[i]
        require(all(tally[TASKS[i]] > 0 for i in retained_indices),
                f"{omitted}: retained endpoint has no labels in {part}")
        if part == "train":
            require(tally[omitted] > 0,
                    f"{omitted}: matched full arm has no omitted supervision in training")
        else:
            tally[omitted] = 0
        parts[part] = ids
        counts[part] = tally
        removed[part] = len(original[part]) - len(ids)
    return parts, counts, removed


def key_for(omitted, fold, seed, arm):
    return f"{PROTOCOL}_{omitted}_F{fold}_S{seed}_{arm}"


def weights_for(params, omitted, arm):
    weights = list(WEIGHTS[params["task_weight_scheme"]])
    if arm == "omission":
        weights[TASKS.index(omitted)] = 0.0
    return weights


def _load_reference(path):
    nested = read_json(path)
    require(nested["protocol"] == NESTED_PROTOCOL and nested["schema"] == NESTED_SCHEMA,
            "Expected the selected nested final manifest")
    require(tuple(nested["seeds"]) == SEEDS and len(nested["runs"]) == 270,
            "Nested source manifest has unexpected seeds or run count")
    for key, expected in (("dataset", DATASET_SHA256), ("combined_split", PRIMARY_SPLIT_SHA256),
                          ("candidate_source", CANDIDATE_SHA256)):
        require(nested[key + "_sha256"] == expected, f"Frozen {key} does not match the reference")
        _verify_hash(nested[key], expected, key)
    inventory_path = Path(nested["tuning_inventory"])
    _verify_hash(inventory_path, nested["tuning_inventory_sha256"], "frozen tuning inventory")
    require((inventory_path.parent / "ALL_TUNING_FROZEN").is_file(),
            "The global tuning freeze marker is missing")
    inventory = read_json(inventory_path)
    require(inventory["action"] == "finalize" and not inventory["incomplete"]
            and inventory["complete_study_count"] == len(inventory["studies"]) == 90,
            "Nested tuning must be frozen before building LOTO")
    pagtn_studies = [s for s in inventory["studies"]
                    if s["backbone"].lower() == "pagtn" and s["mode"].lower() == "mtl"]
    frozen_by_fold = {s["fold"]: s for s in pagtn_studies}
    require(len(pagtn_studies) == 5 and set(frozen_by_fold) == set(range(5)),
            "Frozen tuning inventory lacks exactly one PAGTN-MTL winner per fold")
    candidates = read_json(nested["candidate_source"])["pagtn"]

    model_paths = [p for p in nested["source_files"]
                   if Path(p).as_posix().endswith("/src/multi_task/model.py")]
    rng_paths = [p for p in nested["source_files"]
                 if Path(p).as_posix().endswith("/src/nested_final_v1/lightning_state.py")]
    require(len(model_paths) == len(rng_paths) == 1, "Pinned PAGTN model or RNG source missing")
    model_source, rng_source = model_paths[0], rng_paths[0]
    for item in (model_source, rng_source):
        _verify_hash(item, nested["source_files"][item], "pinned training source")

    pagtn_runs = [r for r in nested["runs"] if r["backbone"] == "pagtn" and r["mode"] == "mtl"]
    by_fold = {}
    require(len(pagtn_runs) == 15, "Source manifest lacks 15 nested PAGTN-MTL refits")
    for fold in range(5):
        matches = [r for r in pagtn_runs if r["fold"] == fold]
        expected_keys = {f"{NESTED_PROTOCOL}_primary_pagtn_mtl_ALL_F{fold}_S{s}" for s in SEEDS}
        require(len(matches) == 3 and {r["run_key"] for r in matches} == expected_keys
                and {r["seed"] for r in matches} == set(SEEDS),
                f"Incomplete PAGTN nested run identities at fold {fold}")
        run = matches[0]
        require(all(r["task"] is None and r["csv"] == nested["dataset"]
                    and r["split"] == nested["combined_split"]
                    and all(r[k] == run[k] for k in
                            ("run_config", "run_config_sha256", "candidate_id", "params"))
                    for r in matches), f"Inconsistent PAGTN nested runs at fold {fold}")
        _verify_hash(run["run_config"], run["run_config_sha256"], "selected configuration")
        configuration = read_json(run["run_config"])
        study = frozen_by_fold[fold]
        cid = run["candidate_id"]
        require(type(cid) is int and 0 <= cid < len(candidates)
                and candidates[cid]["candidate_id"] == cid,
                f"Unexpected frozen candidate ID at fold {fold}")
        params = {k: v for k, v in candidates[cid].items() if k != "candidate_id"}
        training = {**TRAINING, "mtl_task_weight_scheme": params["task_weight_scheme"]}
        require(study["ready_to_freeze"] and study["trial_counts"]["COMPLETE"] == 10
                and not any(study["trial_counts"].get(s, 0) for s in ("RUNNING", "WAITING", "PRUNED"))
                and study["candidate_file_sha256"] == CANDIDATE_SHA256
                and study["best_candidate_id"] == cid
                and study["best_params"] == params == run["params"],
                f"Fold {fold} does not reference the frozen PAGTN-MTL winner")
        require(configuration["schema"] == NESTED_SCHEMA
                and configuration["protocol_tag"] == NESTED_PROTOCOL
                and configuration["backbone"] == "pagtn" and configuration["mode"] == "mtl"
                and configuration["task"] is None and configuration["fold"] == fold
                and configuration["candidate_id"] == cid
                and configuration["tuning_study"] == study["study_name"]
                and configuration["best_trial"] == study["best_trial"]
                and configuration["selected_params"] == params
                and configuration["training"] == training
                and configuration["task_weight_scheme"] == params["task_weight_scheme"]
                and configuration["csv_sha256"] == DATASET_SHA256
                and configuration["split_sha256"] == PRIMARY_SPLIT_SHA256
                and configuration["tuning_inventory_sha256"] == nested["tuning_inventory_sha256"],
                f"Frozen selection provenance disagrees at fold {fold}")
        by_fold[fold] = {"params": params, "training": training,
                         "selected_config": run["run_config"],
                         "selected_config_sha256": run["run_config_sha256"]}
    return nested, by_fold, model_source, rng_source


def load_case(manifest, case):
    """Load the immutable IDs of a single shared full/omission case."""
    case_index = case["case_index"]
    require(manifest["cases"][case_index] == case, "Case is absent from the manifest")
    _verify_hash(case["split"], case["split_sha256"], "matched split")
    payload = read_json(case["split"])
    require(payload["protocol"] == PROTOCOL and payload["case_index"] == case_index
            and payload["omitted"] == case["omitted"] and payload["fold"] == case["fold"],
            "Matched split identity disagrees with manifest case")
    parts = {part: payload[part] for part in PARTS}
    _check_ids(parts, DATASET_ROWS)
    require(all(len(parts[part]) == case["sizes"][part] for part in PARTS),
            "Matched split size disagrees with manifest case")
    return parts


def load_manifest(path):
    """Verify immutable sources, selected configurations, and planned run coverage."""
    path = Path(path).resolve()
    manifest = read_json(path)
    require(manifest["protocol"] == PROTOCOL and len(manifest["cases"]) == 40
            and len(manifest["runs"]) == 240, "Unexpected matched LOTO manifest")
    require(manifest["dataset_sha256"] == DATASET_SHA256
            and manifest["combined_split_sha256"] == PRIMARY_SPLIT_SHA256,
            "Matched LOTO requires the frozen primary dataset and split")
    _verify_hash(manifest["nested_manifest"], manifest["nested_manifest_sha256"], "source manifest")
    nested, selected, model_source, rng_source = _load_reference(manifest["nested_manifest"])
    require(manifest["dataset"] == nested["dataset"]
            and manifest["combined_split"] == nested["combined_split"],
            "Matched LOTO input paths differ from the frozen reference")
    require(manifest["model_source"] == model_source and manifest["rng_source"] == rng_source,
            "Matched LOTO training sources differ from nested source")
    sources = manifest["sources"]
    require(set(sources) == {str(p) for p in package_paths()} | {model_source, rng_source},
            "Matched LOTO production source catalogue changed")
    for file, digest in sources.items():
        _verify_hash(file, digest, "matched LOTO source")
    expected_cases = { (task, fold) for task in TASKS for fold in range(5) }
    for i, case in enumerate(manifest["cases"]):
        pair = (case["omitted"], case["fold"])
        require(case["case_index"] == i and pair in expected_cases, "Duplicate or invalid case")
        expected_cases.remove(pair)
        split = Path(case["split"])
        require(split.parent == path.parent / "splits", "Matched split lies outside the prepared directory")
        require(set(case["counts"]) == set(PARTS), "Case is missing a partition's label counts")
        for part in PARTS:
            counts = case["counts"][part]
            require(set(counts) == set(TASKS), "Case label counting tasks differ")
            require(all(type(n) is int and 0 <= n <= case["sizes"][part] for n in counts.values()),
                    "Invalid matched label counts")
            require(all(n > 0 for task, n in counts.items() if task != case["omitted"]),
                    "Retained endpoint lacks support")
            require((counts[case["omitted"]] > 0) == (part == "train"),
                    "Invalid omitted-endpoint support or evaluation mask")
    require(not expected_cases, "Matched case coverage incomplete")
    expected_runs = {(case["case_index"], seed, arm) for case in manifest["cases"]
                     for seed in SEEDS for arm in ARMS}
    for i, run in enumerate(manifest["runs"]):
        identifier = (run["case_index"], run["seed"], run["arm"])
        require(run["run_index"] == i and identifier in expected_runs, "Duplicate or invalid run")
        expected_runs.remove(identifier)
        case = manifest["cases"][run["case_index"]]
        require(run["omitted"] == case["omitted"] and run["fold"] == case["fold"],
                "Run disagrees with shared case")
        require(all(run[k] == v for k, v in selected[run["fold"]].items()),
                "Run differs from fold-specific frozen selection")
        require(run["run_key"] == key_for(run["omitted"], run["fold"], run["seed"], run["arm"])
                and run["weights"] == weights_for(run["params"], run["omitted"], run["arm"]),
                "Run key or loss coefficients disagree with the protocol")
    require(not expected_runs, "The 240-run matrix is incomplete")
    return manifest
