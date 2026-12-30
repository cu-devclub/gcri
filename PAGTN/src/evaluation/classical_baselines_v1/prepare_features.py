#!/usr/bin/env python
"""Validate immutable inputs, initialize 30-candidate studies, cache structure features."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
import time

from protocol import (EXPECTED_DATASET_SHA256, EXPECTED_SPLIT_SHA256, EXPECTED_LABELS,
                      EXPECTED_ROWS, TASKS, atomic_json, definition, initialize_database,
                      object_sha, sha256)

def validate_inputs(dataset: Path, splits: Path, *, synthetic: bool = False):
    import numpy as np
    import pandas as pd
    dataset_hash, split_hash = sha256(dataset), sha256(splits)
    if not synthetic and (dataset_hash != EXPECTED_DATASET_SHA256 or split_hash != EXPECTED_SPLIT_SHA256):
        raise RuntimeError('Dataset or primary nested split SHA-256 differs from frozen reference.')
    frame = pd.read_csv(dataset).reset_index(drop=True)
    split = json.loads(splits.read_text(encoding='utf-8'))
    if split['dataset_sha256'] != dataset_hash or split['total_rows'] != len(frame):
        raise RuntimeError('Split dataset provenance mismatch.')
    if set(split['task_order']) != set(TASKS) or len(split['folds']) != 5:
        raise RuntimeError('Split tasks or fold count changed.')
    required = {'inchi', 'smiles', *TASKS, *(f'{t}_value' for t in TASKS)}
    if not required <= set(frame) or frame.inchi.isna().any() or frame.inchi.duplicated().any():
        raise RuntimeError('Required columns or unique molecular identities are missing.')
    if frame.smiles.isna().any():
        raise RuntimeError('Missing standardized SMILES.')
    if not synthetic and len(frame) != EXPECTED_ROWS:
        raise RuntimeError('Unexpected dataset size.')
    y = np.full((len(frame), len(TASKS)), np.nan, dtype=np.float32)
    mask = np.zeros(y.shape, dtype=bool)
    for j, task in enumerate(TASKS):
        if not frame[task].isin([0, 1]).all():
            raise RuntimeError(f'{task}: availability is not binary.')
        selected = frame[task].to_numpy() == 1
        values = frame.loc[selected, f'{task}_value'].to_numpy(dtype=np.float32)
        if not np.isfinite(values).all():
            raise RuntimeError(f'{task}: observed target is nonfinite.')
        if not synthetic and int(selected.sum()) != EXPECTED_LABELS[task]:
            raise RuntimeError(f'{task}: observed-label count differs.')
        y[selected, j] = values
        mask[:, j] = selected
    universe, all_test = set(range(len(frame))), []
    counts = []
    for i, fold in enumerate(split['folds']):
        if int(fold.get('fold', i)) != i:
            raise RuntimeError('Fold order changed.')
        parts = {p: list(map(int, fold[p + '_row_ids'])) for p in ('inner_train', 'inner_val', 'outer_test')}
        sets = {p: set(rows) for p, rows in parts.items()}
        if any(len(parts[p]) != len(sets[p]) for p in parts):
            raise RuntimeError('Duplicate partition row IDs.')
        if any(sets[a] & sets[b] for a, b in (('inner_train','inner_val'),('inner_train','outer_test'),('inner_val','outer_test'))):
            raise RuntimeError('Molecular partitions overlap.')
        if set.union(*sets.values()) != universe:
            raise RuntimeError('Partitions do not cover all molecular rows.')
        for p, rows in parts.items():
            observed_counts = {task: int(mask[rows, j].sum()) for j, task in enumerate(TASKS)}
            if min(observed_counts.values()) <= 0:
                raise RuntimeError(f'Fold {i}/{p}: an endpoint has no labels.')
            if p + '_label_counts' in fold and observed_counts != fold[p + '_label_counts']:
                raise RuntimeError('Observed endpoint counts disagree with immutable split.')
            counts.append(dict(fold=i, partition=p, molecules=len(rows), **observed_counts))
        all_test.extend(parts['outer_test'])
    if len(all_test) != len(frame) or set(all_test) != universe:
        raise RuntimeError('Outer-test assignments do not cover each molecule exactly once.')
    return frame, split, y, mask, counts

def prepare(dataset: Path, splits: Path, output: Path, skip_features=False):
    import numpy as np
    frame, split, y, mask, counts = validate_inputs(dataset, splits)
    output.mkdir(parents=True, exist_ok=True)
    frozen = definition()
    definition_path = output / 'protocol.json'
    if definition_path.exists() and json.loads(definition_path.read_text()) != frozen:
        raise RuntimeError('Protocol changed; use a new namespace.')
    atomic_json(definition_path, frozen)
    meta = {'schema': frozen['schema'], 'dataset': str(dataset.resolve()), 'splits': str(splits.resolve()),
            'dataset_sha256': sha256(dataset), 'splits_sha256': sha256(splits),
            'definition_sha256': object_sha(frozen), 'rows': len(frame), 'labels': int(mask.sum()),
            'task_order': list(TASKS), 'source_sha256': {
                name: sha256(Path(__file__).with_name(name)) for name in ('protocol.py', 'prepare_features.py')}}
    manifest_path = output / 'input_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != meta:
        raise RuntimeError('Input or feature-generation source provenance changed; use a new namespace.')
    atomic_json(manifest_path, meta)
    if not (output / 'identities.csv').exists():
        frame[['inchi','smiles']].to_csv(output / 'identities.csv', index_label='row_id')
    for name, array in (('targets.npy', y), ('availability.npy', mask)):
        dest = output / name
        if dest.exists():
            existing = np.load(dest)
            if not np.array_equal(existing, array, equal_nan=True):
                raise RuntimeError('Existing cached targets/masks differ.')
        else:
            np.save(dest, array)
    atomic_json(output / 'partition_endpoint_counts.json', counts)
    initialize_database(output, frozen)
    if not skip_features:
        features(output)
    print(json.dumps({'status':'PASS', 'rows':len(frame), 'observed_labels':int(mask.sum()),
                      'studies':80, 'queued_tuning_fits':2400, 'features_skipped':skip_features}))

def features(output: Path):
    import numpy as np
    import pandas as pd
    import rdkit
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Descriptors, rdFingerprintGenerator
    RDLogger.DisableLog('rdApp.warning')
    meta = json.loads((output / 'input_manifest.json').read_text())
    for name, expected in meta['source_sha256'].items():
        if sha256(Path(__file__).with_name(name)) != expected:
            raise RuntimeError('Feature-generation source changed since input preparation.')
    frame = pd.read_csv(output / 'identities.csv')
    names_and_functions = tuple(Descriptors._descList)
    frozen = {'rdkit_version':rdkit.__version__, 'morgan':{'radius':2, 'fpSize':2048,
               'includeChirality':False, 'countSimulation':False},
              'descriptor_names':[name for name, _ in names_and_functions],
              'descriptor_policy':'RDKit.Chem.Descriptors._descList, frozen version/name order; no 3D conformers',
              'rows':len(frame), 'input_manifest_sha256':sha256(output / 'input_manifest.json')}
    config_path = output / 'features_definition.json'
    if config_path.exists() and json.loads(config_path.read_text()) != frozen:
        raise RuntimeError('RDKit version or feature definition changed; use new namespace.')
    atomic_json(config_path, frozen)
    complete_path = output / 'FEATURES_COMPLETE.json'
    if complete_path.exists():
        complete = json.loads(complete_path.read_text())
        if complete['definition_sha256'] != sha256(config_path):
            raise RuntimeError('Completed feature definition is stale.')
        for name, h in complete['feature_sha256'].items():
            if sha256(output / name) != h:
                raise RuntimeError('Feature cache checksum failed.')
        print('Feature cache already complete and checksummed.', flush=True)
        return
    progress_path = output / 'features_progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {
        'next_row':0, 'descriptor_errors':{}, 'nonfinite_descriptors':0}
    start = int(progress['next_row'])
    mode = 'r+' if progress_path.exists() else 'w+'
    morgan = np.lib.format.open_memmap(output/'morgan.npy', mode=mode, dtype=np.uint8, shape=(len(frame),2048))
    descriptors = np.lib.format.open_memmap(output/'rdkit2d.npy', mode=mode, dtype=np.float32,
                                          shape=(len(frame),len(names_and_functions)))
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048,
        includeChirality=False, countSimulation=False)
    started = time.monotonic()
    for i in range(start, len(frame)):
        mol = Chem.MolFromSmiles(str(frame.iloc[i]['smiles']))
        if mol is None:
            raise RuntimeError(f'Unparseable standardized SMILES at source row {i}; no molecule dropped.')
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), morgan[i])
        for j, (name, function) in enumerate(names_and_functions):
            try:
                value = float(function(mol))
                if not np.isfinite(value) or abs(value) > np.finfo(np.float32).max:
                    value = np.nan
                    progress['nonfinite_descriptors'] += 1
            except Exception:
                value = np.nan
                progress['descriptor_errors'][name] = progress['descriptor_errors'].get(name,0)+1
            descriptors[i,j] = value
        if (i+1) % 256 == 0 or i+1 == len(frame):
            morgan.flush(); descriptors.flush()
            progress['next_row'] = i+1
            atomic_json(progress_path, progress)
            print(json.dumps({'stage':'features','completed_rows':i+1,'total_rows':len(frame),
                              'elapsed_this_process_seconds':round(time.monotonic()-started,2)}),flush=True)
    if not np.isfinite(morgan).all():
        raise RuntimeError('Nonfinite Morgan features.')
    if np.isinf(descriptors).any():
        raise RuntimeError('Infinite descriptor feature escaped nonfinite handling.')
    hashes = {name:sha256(output/name) for name in ('morgan.npy','rdkit2d.npy','targets.npy','availability.npy','identities.csv')}
    atomic_json(complete_path, {'status':'PASS','definition_sha256':sha256(config_path),
                'feature_sha256':hashes, 'rdkit_version':rdkit.__version__, 'descriptor_count':len(names_and_functions),
                'rows':len(frame), 'descriptor_errors':progress['descriptor_errors'],
                'nonfinite_descriptors':progress['nonfinite_descriptors']})
    print('Feature cache completed and checksummed.',flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--dataset',type=Path,required=True)
    prep.add_argument('--splits',type=Path,required=True)
    prep.add_argument('--output',type=Path,required=True)
    prep.add_argument('--skip-features',action='store_true')
    feat = sub.add_parser('features')
    feat.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.command == 'prepare':
        prepare(args.dataset,args.splits,args.output,args.skip_features)
    else:
        features(args.output)

if __name__ == '__main__':
    main()
