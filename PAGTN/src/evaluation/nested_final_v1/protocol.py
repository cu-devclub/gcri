"""Immutable final-refit definitions for the previously authorized NESTED10_V1 study."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

SCHEMA='gcri_nested10_selected_final_v1'
PROTOCOL_TAG='NESTED10_FINAL_V1'
DATASET_SHA256='b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b'
PRIMARY_SPLIT_SHA256='03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0'
CANDIDATE_SOURCE_SHA256='b4fe2f29ec988a086bec42b5f6da7a9e226e4a4dd44355cddd346e3aad09cad6'
FINAL_SEEDS=(72,172,272)
INTERNAL_TASK_ORDER=('SP-KV','NP-KV','P-KV','SP-VAN','NP-VAN','P-VAN','MP-KV','MP-VAN')
TASK_WEIGHTS={'equal':(1.,)*8,'balanced':(8.9,1.7,3.0,1.0,2.3,3.1,20.3,24.4)}
TRAINING={'batch_size':32,'weight_decay':0.0,'max_epochs':200,'min_epochs':50,'patience':30,'min_delta':0.001}

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def atomic_json(path,payload):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,path)

def split_expected_hash(scheme):
    if scheme!='primary': raise ValueError('Selected final comparison uses the original primary partitions only.')
    return PRIMARY_SPLIT_SHA256

def run_key(backbone,scheme,mode,fold,seed,task=None):
    if backbone not in ('pagtn','deepgcn') or scheme!='primary' or mode not in ('stl','mtl'):
        raise ValueError('Invalid final run identity.')
    if fold not in range(5) or seed not in FINAL_SEEDS: raise ValueError('Invalid final fold/seed.')
    if (mode=='stl')!=(task is not None) or (task is not None and task not in INTERNAL_TASK_ORDER):
        raise ValueError('Invalid endpoint/mode combination.')
    return f'{PROTOCOL_TAG}_{scheme}_{backbone}_{mode}_{task or "ALL"}_F{fold}_S{seed}'

def load_selected_config(path):
    p=Path(path); data=json.loads(p.read_text(encoding='utf-8'))
    if data.get('schema')!=SCHEMA or data.get('protocol_tag')!=PROTOCOL_TAG:
        raise ValueError('Selected-final configuration schema/tag mismatch.')
    if data.get('training')!={**TRAINING,'mtl_task_weight_scheme':data.get('task_weight_scheme')}:
        raise ValueError('Selected-final training settings changed.')
    if data.get('candidate_source_sha256')!=CANDIDATE_SOURCE_SHA256 or tuple(data.get('seeds',()))!=FINAL_SEEDS:
        raise ValueError('Candidate definition or final seeds changed.')
    candidate_path=Path(data['candidate_source'])
    if sha256(candidate_path)!=CANDIDATE_SOURCE_SHA256: raise RuntimeError('Candidate source changed.')
    candidates=json.loads(candidate_path.read_text(encoding='utf-8'))
    expected={k:v for k,v in candidates[data['backbone']][data['candidate_id']].items()
              if k!='candidate_id' and not (data['mode']=='stl' and k=='task_weight_scheme')}
    if data['selected_params']!=expected: raise RuntimeError('Selected parameters differ from the chosen predefined candidate.')
    inventory=Path(data['tuning_inventory'])
    if sha256(inventory)!=data['tuning_inventory_sha256']: raise RuntimeError('Finalized tuning inventory changed.')
    for name,expected_hash in data['source_files'].items():
        if sha256(Path(name))!=expected_hash: raise RuntimeError(f'Final runtime source changed: {name}')
    return data
