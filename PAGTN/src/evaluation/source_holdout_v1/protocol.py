"""Frozen exploratory source holdouts; no tuning or condition-specific claims."""
from __future__ import annotations
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

SCHEMA = 'gcri_source_holdout_v1'
TAG = 'SOURCE_HOLDOUT_V1'
DATASET_SHA256 = 'b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b'
TASKS = ('SP-KV','NP-KV','P-KV','SP-VAN','NP-VAN','P-VAN','MP-KV','MP-VAN')
DISPLAY_TASKS = ('NP-KV','SP-KV','MP-KV','P-KV','NP-VAN','SP-VAN','MP-VAN','P-VAN')
SEEDS = (72,172,272)
PARAMS = {'candidate_id':4,'num_layers':3,'hidden_features':256,'dropout':0.2,
          'learning_rate':0.0003,'num_heads':4,'step_size':70,'gamma':0.5}
TRAINING = {'batch_size':32,'weight_decay':0.0,'min_epochs':50,'max_epochs':200,
            'patience':30,'min_delta':0.001,'task_weights':[1.0]*8,'loss':'MSE',
            'mtl_loss_normalization':'sum_masked_squared_error / sum_observed_labels',
            'validation_fraction':0.2,'split_seed':72}
HOLDOUTS = {
 'mp_k_xu2019': {'task':'MP-KV','doi':'10.1016/j.chroma.2019.01.011','column':'DB-624','test_labels':42,
                 'remaining_target_labels_before_validation':36},
 'mp_vdk_1985': {'task':'MP-VAN','doi':'10.1016/0021-9673(85)80005-4','column':'DB-1701','test_labels':19,
                  'remaining_target_labels_before_validation':35},
}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def atomic_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)

def read_csv(path):
    path=Path(path)
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'rt',encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def write_csv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    rows=list(rows);fields=fields or (list(rows[0]) if rows else [])
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def norm_doi(value):
    value=str(value or '').strip().lower()
    for prefix in ('https://doi.org/','http://doi.org/','https://dx.doi.org/','doi.org/','doi:'):
        if value.startswith(prefix): value=value[len(prefix):]
    return value.strip().rstrip('.')

def key(holdout,mode,seed):
    if holdout not in HOLDOUTS or mode not in ('mtl','stl') or seed not in SEEDS: raise ValueError('Unknown run')
    return f'{TAG}_{holdout}_{mode}_S{seed}'

def frozen_sources():
    here=Path(__file__).resolve().parent
    return {str(p.relative_to(here)).replace('\\','/'):sha256(p) for p in sorted(here.rglob('*'))
            if p.is_file() and (p.suffix in ('.py','.sh') or p.name in ('VENDOR_SOURCES.json','REFERENCE_CONFIG.json','PROTOCOL.md')) and '__pycache__' not in p.parts
            and not any(x in p.parts for x in ('prepared','results','tests_tmp'))}

def catalogue_sha256(catalogue):
    return hashlib.sha256(json.dumps(catalogue,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def validate_manifest(path,check_sources=True):
    path=Path(path);m=json.loads(path.read_text(encoding='utf-8'))
    if m.get('schema')!=SCHEMA or m.get('protocol')!=TAG or m.get('params')!=PARAMS or m.get('training')!=TRAINING:
        raise RuntimeError('Manifest protocol differs from frozen source-holdout protocol')
    expected={(h,mode,s) for h in HOLDOUTS for mode in ('mtl','stl') for s in SEEDS}
    if len(m.get('runs',[]))!=12 or {(r['holdout'],r['mode'],r['seed']) for r in m['runs']}!=expected:
        raise RuntimeError('Manifest must contain exactly twelve unique authorized fits')
    root=path.parent
    for rel,digest in m['artifacts'].items():
        if sha256(root/rel)!=digest:raise RuntimeError('Prepared artifact changed: '+rel)
    if check_sources:
        here=Path(__file__).resolve().parent
        for rel,digest in m['source_files'].items():
            if sha256(here/rel)!=digest:raise RuntimeError('Pinned runtime source changed: '+rel)
    if m.get('source_catalogue_sha256')!=catalogue_sha256(m['source_files']):
        raise RuntimeError('Source catalogue digest mismatch')
    return m
