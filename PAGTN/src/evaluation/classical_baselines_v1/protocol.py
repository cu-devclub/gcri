"""Frozen definitions for the separate classical-baseline experiment."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import sqlite3
from pathlib import Path

TAG = 'GCRI_CLASSICAL_RF30_V1'
SCHEMA = 'gcri_classical_rf30_v1'
TARGET_COMPLETE = 30
SEED = 72
FINAL_SEEDS = (72, 172, 272)
TASKS = ('NP-KV', 'SP-KV', 'MP-KV', 'P-KV', 'NP-VAN', 'SP-VAN', 'MP-VAN', 'P-VAN')
REPRESENTATIONS = ('morgan', 'rdkit2d')
EXPECTED_DATASET_SHA256 = 'b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b'
EXPECTED_SPLIT_SHA256 = '03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0'
EXPECTED_LABELS = dict(zip(TASKS, (11049, 406, 78, 3569, 6294, 32068, 54, 3434)))
EXPECTED_ROWS = 45718
DISPLAY = {'SP-KV': 'SNP-K', 'SP-VAN': 'SNP-VDK', 'NP-KV': 'NP-K', 'MP-KV': 'MP-K',
           'P-KV': 'P-K', 'NP-VAN': 'NP-VDK', 'MP-VAN': 'MP-VDK', 'P-VAN': 'P-VDK'}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)

def object_sha(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()

def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)

def candidates() -> list[dict]:
    grid = [dict(n_estimators=n, max_depth=d, min_samples_leaf=l, max_features=f,
                 bootstrap=True, criterion='squared_error')
            for n, d, l, f in itertools.product((256, 512), (None, 16, 32), (1, 2, 4), ('sqrt', 0.1, 0.3))]
    reference = dict(n_estimators=512, max_depth=None, min_samples_leaf=1, max_features='sqrt',
                     bootstrap=True, criterion='squared_error')
    rest = [item for item in grid if item != reference]
    random.Random(SEED).shuffle(rest)
    chosen = [reference, *rest[:TARGET_COMPLETE - 1]]
    assert len({canonical(x) for x in chosen}) == TARGET_COMPLETE
    return [dict(candidate_id=i, **x) for i, x in enumerate(chosen)]

def study_id(representation: str, task: str, fold: int) -> str:
    assert representation in REPRESENTATIONS and task in TASKS and fold in range(5)
    return f'{TAG}_{representation}_{task}_F{fold}'

def connect(output: Path) -> sqlite3.Connection:
    con = sqlite3.connect(output / 'studies.sqlite3', timeout=60)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA busy_timeout=60000')
    return con

def initialize_database(output: Path, definition: dict) -> None:
    with connect(output) as con:
        con.executescript('''
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS studies(
          study_id TEXT PRIMARY KEY, representation TEXT NOT NULL, task TEXT NOT NULL,
          fold INTEGER NOT NULL, selected_candidate INTEGER, frozen_at TEXT);
        CREATE TABLE IF NOT EXISTS fits(
          fit_key TEXT PRIMARY KEY, study_id TEXT NOT NULL, stage TEXT NOT NULL,
          candidate_id INTEGER NOT NULL, seed INTEGER NOT NULL, status TEXT NOT NULL,
          value REAL, artifact_dir TEXT, attempt INTEGER NOT NULL DEFAULT 0,
          updated_at TEXT, error TEXT);
        CREATE TABLE IF NOT EXISTS attempts(
          fit_key TEXT NOT NULL, attempt INTEGER NOT NULL, started_at TEXT NOT NULL,
          finished_at TEXT, status TEXT NOT NULL, error TEXT,
          PRIMARY KEY(fit_key,attempt));
        ''')
        expected = object_sha(definition)
        old = con.execute("SELECT value FROM metadata WHERE key='definition_sha256'").fetchone()
        if old and old[0] != expected:
            raise RuntimeError('Existing study definitions differ; use a new namespace.')
        con.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)', ('definition_sha256', expected))
        for representation in REPRESENTATIONS:
            for task in TASKS:
                for fold in range(5):
                    sid = study_id(representation, task, fold)
                    con.execute('INSERT OR IGNORE INTO studies(study_id,representation,task,fold) VALUES(?,?,?,?)',
                                (sid, representation, task, fold))
                    for candidate in definition['candidates']:
                        cid = candidate['candidate_id']
                        key = f'{sid}_C{cid:02d}_TUNE_S{SEED}'
                        con.execute('INSERT OR IGNORE INTO fits(fit_key,study_id,stage,candidate_id,seed,status) VALUES(?,?,?,?,?,?)',
                                    (key, sid, 'tuning', cid, SEED, 'WAITING'))

def definition() -> dict:
    return {'schema': SCHEMA, 'protocol_tag': TAG, 'target_complete': TARGET_COMPLETE,
            'seed': SEED, 'final_seeds': list(FINAL_SEEDS), 'task_order': list(TASKS),
            'representations': list(REPRESENTATIONS), 'candidates': candidates(),
            'model': 'sklearn.ensemble.RandomForestRegressor',
            'selection': 'minimum inner-validation endpoint MAE; tie -> smallest candidate_id',
            'training_rows': 'same inner-training rows for tuning and selected final refits',
            'outer_test': 'evaluated only in final stage after all studies frozen',
            'imputation': 'descriptor median fitted on inner-training only; keep empty features as zero',
            'target_conversion': 'CSV observed targets cast float32, matching graph tensors',
            'early_stopping': 'none; each forest grows to its prespecified candidate tree count',
            'graph_budget_difference': 'new RF studies: 30 candidates; existing graph protocol: 10 candidates'}
