#!/usr/bin/env python3
"""Select and refit PAGTN on an isolated, external-clean development split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import time
from tempfile import TemporaryDirectory
from contextlib import contextmanager
from pathlib import Path

TASKS = ("SP-KV", "NP-KV", "P-KV", "SP-VAN", "NP-VAN", "P-VAN", "MP-KV", "MP-VAN")
POLAR_TASK = "P-VAN"
MODES = ("MTL", "STL")
SEEDS = (72, 172, 272)
CANDIDATE_IDS = tuple(range(10))
PARAMETERS = {
    "num_layers", "hidden_features", "dropout", "learning_rate", "step_size",
    "gamma", "task_weight_scheme",
}
TRAINING = {
    "batch_size": 32,
    "num_heads": 4,
    "max_epochs": 200,
    "min_epochs": 50,
    "patience": 30,
    "min_delta": 0.001,
}


def sha256(path):
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, content):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def molecule_record(row):
    context = row["inchi"], row["smiles"].strip()
    masks = tuple(int(row[task]) for task in TASKS)
    labels = tuple(float(row[f"{task}_value"] or 0) for task in TASKS)
    return context, masks, labels


def load_archived_row_ids(args, expected, cache):
    with args.feature_row_map.open(encoding="utf-8-sig", newline="") as handle:
        pairs = [
            (int(row["row_id"]), int(row["archived_row_id"]))
            for row in csv.DictReader(handle)
        ]
    indices = {new: old for new, old in pairs}
    if len(pairs) != len(expected) or set(indices) != set(range(len(expected))):
        raise ValueError("Archived feature map must contain exactly one entry per development row")
    source_to_new = {old: new for new, old in indices.items()}
    if len(source_to_new) != len(expected) or not all(0 <= old < cache["rows"] for old in source_to_new):
        raise ValueError("Archived feature map contains repeated or invalid archived row IDs")

    old_id = -1
    with args.feature_archive_csv.open(encoding="utf-8-sig", newline="") as handle:
        for old_id, row in enumerate(csv.DictReader(handle)):
            new_id = source_to_new.get(old_id)
            if new_id is not None and molecule_record(row) != expected[new_id]:
                raise ValueError(f"Archived and filtered identities or labels differ at row {new_id}")
    if old_id + 1 != cache["rows"]:
        raise ValueError("Original feature cache and archived development CSV row counts differ")
    return [indices[new] for new in range(len(expected))]


def load_protocol(args):
    candidates = read_json(args.candidates)["pagtn"]
    if tuple(candidate["candidate_id"] for candidate in candidates) != CANDIDATE_IDS:
        raise ValueError("Expected the ten prespecified PAGTN candidates in order")
    for candidate in candidates:
        if set(candidate) != PARAMETERS | {"candidate_id"}:
            raise ValueError(f"Unexpected parameter names for candidate {candidate['candidate_id']}")
    weights = [candidate["task_weight_scheme"] for candidate in candidates]
    if weights.count("equal") != 5 or weights.count("balanced") != 5:
        raise ValueError("Expected five equal and five balanced MTL candidates")

    hashes = {name: sha256(getattr(args, name)) for name in ("csv", "split", "candidates")}
    hashes.update({
        "trainer": sha256(Path(__file__)),
        "mtl_model": sha256(args.pagtn_source / "multi_task" / "model.py"),
        "stl_model": sha256(args.pagtn_source / "single_task" / "single_task_model_8task.py"),
        "resume_callback": sha256(args.pagtn_source / "source_holdout_v1" / "vendor" / "lightning_state.py"),
    })
    split = read_json(args.split)
    if split["dataset_sha256"] != hashes["csv"] or tuple(split["task_order"]) != TASKS:
        raise ValueError("Dataset hash or task order differs from the common split manifest")
    fold, = split["folds"]
    train_ids, val_ids = fold["inner_train_row_ids"], fold["inner_val_row_ids"]
    if fold.get("train_row_ids", train_ids) != train_ids or fold.get("val_row_ids", val_ids) != val_ids:
        raise ValueError("Modern and legacy manifest aliases disagree")
    if fold.get("outer_test_row_ids"):
        raise ValueError("The development manifest must contain only training and validation")

    expected = []
    counts = dict.fromkeys(TASKS, 0)
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            record = molecule_record(row)
            _, masks, labels = record
            if set(masks) - {0, 1} or not any(masks):
                raise ValueError("Invalid endpoint mask in the development CSV")
            for task, active, label in zip(TASKS, masks, labels):
                if active and (not row[f"{task}_value"] or not math.isfinite(label)):
                    raise ValueError(f"Missing or nonfinite observed label for {task}")
                counts[task] += active
            expected.append(record)
    nrows = len(expected)
    if split["total_rows"] != nrows or sorted(train_ids + val_ids) != list(range(nrows)):
        raise ValueError("Common split does not partition every development row exactly once")

    feature_manifest = args.features / "manifest.json"
    cache = read_json(feature_manifest)
    hashes["features_manifest"] = sha256(feature_manifest)
    if tuple(cache["task_order"]) != TASKS:
        raise ValueError("PAGTN feature cache uses an incompatible task order")
    if args.feature_row_map:
        hashes["feature_row_map"] = sha256(args.feature_row_map)
        hashes["feature_archive_csv"] = sha256(args.feature_archive_csv)
        if cache["source_sha256"] != hashes["feature_archive_csv"]:
            raise ValueError("PAGTN feature cache is not pinned to the archived CSV")
        feature_ids = load_archived_row_ids(args, expected, cache)
    else:
        if (
            cache["source_sha256"] != hashes["csv"]
            or cache["rows"] != nrows
            or cache["task_label_counts"] != counts
        ):
            raise ValueError("PAGTN feature cache does not match the development CSV")
        feature_ids = list(range(nrows))
    if args.command in {"preflight", "initialize"}:
        actual_features = {file.name for file in args.features.glob("*.pt")}
        if any(f"{id_}.pt" not in actual_features for id_ in feature_ids):
            raise ValueError("One or more planned PAGTN feature files are missing")

    target = TASKS.index(POLAR_TASK)
    stl_train = [row_id for row_id in train_ids if expected[row_id][1][target]]
    stl_val = [row_id for row_id in val_ids if expected[row_id][1][target]]
    if not train_ids or not val_ids or not stl_train or not stl_val or min(counts.values()) <= 0:
        raise ValueError("Missing training/validation molecules or observed endpoint labels")
    for key, ids in (("train_label_counts", stl_train), ("val_label_counts", stl_val)):
        if key in fold and fold[key][POLAR_TASK] != len(ids):
            raise ValueError(f"Computed target subset differs from {key} in the split manifest")

    protocol = {
        "protocol": "polar_external_v1",
        "hashes": hashes,
        "candidate_ids": list(CANDIDATE_IDS),
        "task_order": list(TASKS),
        "stl_target": POLAR_TASK,
        "seeds": list(SEEDS),
        "training": TRAINING,
        "endpoint_counts": counts,
        "training_molecules": {"MTL": len(train_ids), "STL": len(stl_train)},
        "validation_molecules": {"MTL": len(val_ids), "STL": len(stl_val)},
        "balanced_weights": [round(math.sqrt(max(counts.values()) / counts[task]), 1) for task in TASKS],
    }
    args.feature_ids = feature_ids
    args.expected_molecules = expected
    return protocol, candidates, {"MTL": (train_ids, val_ids), "STL": (stl_train, stl_val)}


@contextmanager
def exclusive_run(root):
    """Allow a serial GPU lane to resume after ordinary failures or termination."""
    import fcntl

    with (root / ".worker.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another command already holds the run lock for {root}") from error
        yield


def candidate_dir(root, mode, candidate_id):
    return root / "candidates" / mode.lower() / f"{candidate_id:02d}"


def candidate_result(path, expected_protocol, mode, candidate_id):
    result = read_json(path / "result.json")
    if (
        result["protocol"] != expected_protocol
        or result["mode"] != mode
        or result["candidate_id"] != candidate_id
        or result["seed"] != SEEDS[0]
        or not math.isfinite(result["validation_mae"])
        or not (path / result["best_checkpoint"]).is_file()
    ):
        raise ValueError(f"Invalid candidate result: {path}")
    return result


def status(root, protocol):
    output = {}
    for mode in MODES:
        output[mode] = {"complete": [], "remaining": [], "refits_complete": []}
        for candidate_id in CANDIDATE_IDS:
            folder = candidate_dir(root, mode, candidate_id)
            if (folder / "result.json").is_file():
                candidate_result(folder, protocol, mode, candidate_id)
                output[mode]["complete"].append(candidate_id)
            else:
                output[mode]["remaining"].append(candidate_id)
        for seed in SEEDS:
            if (root / "refits" / mode.lower() / str(seed) / "result.json").is_file():
                output[mode]["refits_complete"].append(seed)
    return output


def selected_configurations(root, protocol, candidates):
    selected = {"protocol": protocol, "models": {}}
    for mode in MODES:
        results = [
            candidate_result(candidate_dir(root, mode, candidate_id), protocol, mode, candidate_id)
            for candidate_id in CANDIDATE_IDS
        ]
        best = min(results, key=lambda result: (result["validation_mae"], result["candidate_id"]))
        picked_id = best["candidate_id"]
        selected["models"][mode] = {
            "candidate": candidates[picked_id],
            "validation_mae": best["validation_mae"],
            "candidate_result": str(candidate_dir(root, mode, picked_id) / "result.json"),
        }
    return selected


def prepare_sources(source):
    # The cluster keeps the same PAGTN modules used by nested tuning and refits.
    sys.path[:0] = [
        str(source / "multi_task"), str(source / "single_task"),
        str(source / "source_holdout_v1" / "vendor"), str(source),
    ]


def graph_loaders(args, train_ids, val_ids, *, preload=False, train_generator=None):
    import dgl
    import torch
    from torch.utils.data import DataLoader, Dataset

    task_idx = TASKS.index(POLAR_TASK)

    class GraphRows(Dataset):
        def __init__(self, ids):
            self.ids = ids
            self.loaded = [self.read_row(row_id) for row_id in ids] if preload else None

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, index):
            if self.loaded is not None:
                return self.loaded[index]
            return self.read_row(self.ids[index])

        def read_row(self, row_id):
            archived_id = args.feature_ids[row_id]
            payload = torch.load(
                args.features / f"{archived_id}.pt", map_location="cpu", weights_only=False,
            )
            if int(payload["row_id"]) != archived_id:
                raise ValueError(f"Graph-cache row mismatch at {row_id} (archive {archived_id})")
            graph, labels, masks = payload["graph"], payload["labels"], payload["masks"]
            (inchi, smiles), expected_masks, expected_labels = args.expected_molecules[row_id]
            if payload["InChI"] != inchi or payload["smiles"] != smiles:
                raise ValueError(f"Graph-cache structure mismatch at {row_id} (archive {archived_id})")
            if not torch.equal(masks, torch.tensor(expected_masks, dtype=masks.dtype)):
                raise ValueError(f"Graph-cache endpoint mask mismatch at {row_id} (archive {archived_id})")
            if not torch.equal(labels, torch.tensor(expected_labels, dtype=labels.dtype)):
                raise ValueError(f"Graph-cache label mismatch at {row_id} (archive {archived_id})")
            if graph.ndata["x"].shape[1] != 94 or graph.edata["edge_attr"].shape[1] != 42:
                raise ValueError(f"Incompatible PAGTN features at row {row_id}")
            if labels.shape != (len(TASKS),) or masks.shape != (len(TASKS),):
                raise ValueError(f"Invalid label or mask dimensions at row {row_id}")
            if args.mode == "MTL":
                return graph, labels, masks
            if masks[task_idx].item() != 1:
                raise ValueError(f"Missing {POLAR_TASK} label at STL row {row_id}")
            return graph, labels[task_idx]

    def collate(batch):
        graphs, *targets = zip(*batch)
        return (dgl.batch(graphs), *(torch.stack(values) for values in targets))

    def loader(ids, shuffle):
        return DataLoader(
            GraphRows(ids),
            batch_size=TRAINING["batch_size"],
            shuffle=shuffle,
            num_workers=args.num_workers,
            collate_fn=collate,
            generator=train_generator if shuffle else None,
            persistent_workers=False,
            pin_memory=False,
        )

    return loader(train_ids, True), loader(val_ids, False)


def build_model(mode, candidate, protocol):
    from model import PAGTNLightning
    from single_task_model_8task import PAGTNSingleTaskLightning

    model_parameters = {
        key: value for key, value in candidate.items()
        if key not in {"candidate_id", "task_weight_scheme"}
    }
    model_parameters.update(
        num_heads=TRAINING["num_heads"],
        output_node_features=candidate["hidden_features"],
    )
    if mode == "STL":
        return PAGTNSingleTaskLightning(**model_parameters)
    weights = [1.0] * len(TASKS) if candidate["task_weight_scheme"] == "equal" else protocol["balanced_weights"]
    return PAGTNLightning(
        n_tasks=len(TASKS), log_train_task_metrics=False, task_weights=tuple(weights),
        **model_parameters,
    )


def cpu_probe(args, protocol, ids, candidates):
    import torch
    from pytorch_lightning import Trainer, seed_everything

    torch.set_num_threads(2)
    for mode in MODES:
        seed_everything(SEEDS[0], workers=True)
        args.mode = mode
        args.num_workers = 0
        train_ids, val_ids = (set_ids[:TRAINING["batch_size"]] for set_ids in ids[mode])
        train_loader, val_loader = graph_loaders(args, train_ids, val_ids, preload=True)
        graph, *targets = next(iter(val_loader))
        model = build_model(mode, candidates[4], protocol).eval()
        with torch.inference_mode():
            values = model(graph)
        expected = targets[0].shape
        if values.shape != expected or not torch.isfinite(values).all():
            raise RuntimeError(f"{mode} CPU inference did not produce finite values matching {expected}")
        with TemporaryDirectory(prefix="pagtn-polar-cpu-probe-") as temporary:
            trainer = Trainer(
                accelerator="cpu", devices=1, max_epochs=1, num_sanity_val_steps=0,
                limit_train_batches=1, limit_val_batches=1, logger=False,
                enable_checkpointing=False, enable_progress_bar=False,
                enable_model_summary=False, default_root_dir=temporary,
            )
            trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        monitor = "val_mae_avg" if mode == "MTL" else "val_mae"
        metric = trainer.callback_metrics.get(monitor)
        if trainer.global_step != 1 or metric is None or not torch.isfinite(metric):
            raise RuntimeError(f"{mode} CPU training or validation probe failed")
        print(f"{mode} CPU probe passed: prediction shape {list(values.shape)} and one fit/validation batch")


def train(args, protocol, ids, candidate, directory, seed):
    import torch
    import wandb
    from pytorch_lightning import Trainer, seed_everything
    from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger, WandbLogger

    from lightning_state import EpochRNGState, EpochTimeGuard

    result_path = directory / "result.json"
    if result_path.exists():
        result = read_json(result_path)
        if (
            result["protocol"] != protocol
            or result["mode"] != args.mode
            or result["candidate_id"] != candidate["candidate_id"]
            or result["seed"] != seed
            or not (directory / result["best_checkpoint"]).is_file()
        ):
            raise ValueError(f"Existing result disagrees with the requested run: {result_path}")
        print(f"Run already complete: {result_path}")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("GPU training requires an allocated CUDA device. Use probe for CPU verification.")
    directory.mkdir(parents=True, exist_ok=True)
    last = directory / "last.ckpt"
    run_state = {
        "protocol": protocol, "mode": args.mode, "candidate": candidate, "seed": seed,
        "phase": args.command,
    }
    state_path = directory / "run.json"
    if state_path.exists():
        if read_json(state_path) != run_state:
            raise ValueError(f"Cannot resume a different run in {directory}")
    else:
        write_json(state_path, run_state)

    guard = EpochTimeGuard(args.allocation_seconds)
    torch.set_float32_matmul_precision("medium")
    seed_everything(seed, workers=True)
    model = build_model(args.mode, candidate, protocol)
    generator = torch.Generator().manual_seed(seed)
    train_loader, val_loader = graph_loaders(
        args, *ids[args.mode], preload=True, train_generator=generator,
    )
    monitor = "val_mae_avg" if args.mode == "MTL" else "val_mae"
    checkpoint = ModelCheckpoint(
        dirpath=directory, monitor=monitor, mode="min", save_top_k=1,
        save_last=True, filename="best-{epoch:03d}-{step}",
    )
    callbacks = [
        checkpoint, LearningRateMonitor(logging_interval="epoch"),
        EpochRNGState(generator, identity=run_state), guard,
        EarlyStopping(
            monitor=monitor, mode="min", patience=TRAINING["patience"],
            min_delta=TRAINING["min_delta"],
        ),
    ]
    run = wandb.init(
        project=args.wandb_project, mode="online", dir=str(directory), config=run_state,
        group=f"polar-external-v1-{args.mode.lower()}",
        name=f"{args.command}-{args.mode.lower()}-{candidate['candidate_id']}-seed{seed}",
        job_type=args.command, settings=wandb.Settings(init_timeout=300),
    )
    try:
        if run is None or run.offline:
            raise RuntimeError("Training requires an online W&B run")
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        trainer = Trainer(
            accelerator="gpu", devices=1, max_epochs=TRAINING["max_epochs"],
            min_epochs=TRAINING["min_epochs"], callbacks=callbacks,
            logger=[
                CSVLogger(save_dir=directory, name="metrics"),
                WandbLogger(experiment=run, log_model=False),
            ],
            log_every_n_steps=200, enable_model_summary=False, enable_progress_bar=False,
        )
        trainer.fit(
            model, train_dataloaders=train_loader, val_dataloaders=val_loader,
            ckpt_path=str(last) if last.is_file() else None,
        )
        if guard.triggered:
            if not last.is_file():
                raise RuntimeError("Wall-time rollover reached without a resumable checkpoint")
            print(f"Paused on wall-time guard. Retry the same run to resume from {last}.")
            raise SystemExit(75)
        if checkpoint.best_model_score is None or not checkpoint.best_model_path or not last.is_file():
            raise RuntimeError("Expected a best validation checkpoint and a resumable last checkpoint")
        checkpoint_path = Path(checkpoint.best_model_path)
        result = {
            "protocol": protocol,
            "mode": args.mode,
            "candidate_id": candidate["candidate_id"],
            "seed": seed,
            "validation_metric": monitor,
            "validation_mae": float(checkpoint.best_model_score.detach().cpu()),
            "best_checkpoint": checkpoint_path.name,
            "best_checkpoint_sha256": sha256(checkpoint_path),
            "epochs": int(trainer.current_epoch),
            "optimizer_updates": int(trainer.global_step),
            "elapsed_seconds_this_attempt": time.monotonic() - started,
            "peak_gpu_bytes_this_attempt": int(torch.cuda.max_memory_allocated()),
        }
        write_json(result_path, result)
        run.summary.update({key: value for key, value in result.items() if key != "protocol"})
    finally:
        if run is not None:
            run.finish()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("preflight", "probe", "initialize", "status", "candidate", "select", "refit"),
    )
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--feature-row-map", type=Path)
    parser.add_argument("--feature-archive-csv", type=Path)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--pagtn-source", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--candidate-id", type=int, choices=CANDIDATE_IDS)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--allocation-seconds", type=int, default=28200)
    parser.add_argument("--wandb-project", default="GCRI-PAGTN-Polar-External-V1")
    args = parser.parse_args()
    if args.command not in {"preflight", "probe"} and args.run_root is None:
        parser.error("this command requires --run-root")
    if args.command in {"candidate", "refit"} and not args.mode:
        parser.error("this command requires --mode")
    if args.command == "candidate" and args.candidate_id is None:
        parser.error("candidate requires --candidate-id")
    if args.command == "refit" and args.seed is None:
        parser.error("refit requires --seed")
    if bool(args.feature_row_map) != bool(args.feature_archive_csv):
        parser.error("--feature-row-map and --feature-archive-csv must be supplied together")
    if args.num_workers < 0 or args.allocation_seconds <= 0:
        parser.error("--num-workers must be nonnegative and --allocation-seconds must be positive")
    if args.run_root:
        args.run_root = args.run_root.resolve()
    return args


def main():
    args = parse_args()
    protocol, candidates, ids = load_protocol(args)
    if args.command == "preflight":
        print(json.dumps(protocol, indent=2))
        return
    if args.command == "probe":
        prepare_sources(args.pagtn_source)
        cpu_probe(args, protocol, ids, candidates)
        return

    root = args.run_root
    plan = root / "protocol.json"
    if args.command == "initialize":
        root.mkdir(parents=True, exist_ok=True)
    elif not plan.is_file():
        raise FileNotFoundError(f"Initialize the run root before {args.command}: {plan}")

    with exclusive_run(root):
        if plan.is_file() and read_json(plan) != protocol:
            raise ValueError(f"Run root is pinned to a different protocol: {plan}")
        if args.command == "initialize":
            if not plan.is_file():
                write_json(plan, protocol)
            print(json.dumps(status(root, protocol), indent=2))
        elif args.command == "status":
            print(json.dumps(status(root, protocol), indent=2))
        elif args.command == "select":
            selected = selected_configurations(root, protocol, candidates)
            write_json(root / "selection.json", selected)
            print(json.dumps(selected, indent=2))
        elif args.command == "candidate":
            prepare_sources(args.pagtn_source)
            folder = candidate_dir(root, args.mode, args.candidate_id)
            train(args, protocol, ids, candidates[args.candidate_id], folder, SEEDS[0])
        else:
            prepare_sources(args.pagtn_source)
            selected = read_json(root / "selection.json")
            if selected != selected_configurations(root, protocol, candidates):
                raise ValueError("Saved selection does not match the completed candidate results")
            candidate = selected["models"][args.mode]["candidate"]
            folder = root / "refits" / args.mode.lower() / str(args.seed)
            train(args, protocol, ids, candidate, folder, args.seed)


if __name__ == "__main__":
    main()
