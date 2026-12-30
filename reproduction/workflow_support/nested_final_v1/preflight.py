#!/usr/bin/env python
"""CPU-only final-manifest/source/data/cache and environment preflight."""
from __future__ import annotations
import argparse
import importlib
import json
import os
from pathlib import Path
import py_compile
import subprocess
import sys
from protocol import (SCHEMA,PROTOCOL_TAG,DATASET_SHA256,PRIMARY_SPLIT_SHA256,FINAL_SEEDS,
    INTERNAL_TASK_ORDER,load_selected_config,sha256,atomic_json)
from run_one import command_for

def check_imports(backbone,pagtn_root,deepgcn_root):
    import certifi
    os.environ['REQUESTS_CA_BUNDLE']=certifi.where(); os.environ['SSL_CERT_FILE']=certifi.where()
    import torch
    import dgl
    import numpy
    import pandas
    import wandb
    if backbone=='pagtn':
        sys.path[:0]=[str(pagtn_root/'src/multi_task'),str(pagtn_root/'src/single_task'),str(pagtn_root)]
        import pytorch_lightning
        from datamodule import PagtnDataModuleMTL
        from model import PAGTNLightning
        from single_task_datamodule_8task import PagtnSingleTaskDataModule
        from single_task_model_8task import PAGTNSingleTaskLightning
        import lightning_state
    else:
        sys.path[:0]=[str(deepgcn_root/'src/gcri'),str(deepgcn_root/'src/gcri_mtl'),str(deepgcn_root/'src/upstream'),str(deepgcn_root/'src')]
        from gcri_data import IndexedGraphDataset
        from gcri_mtl import DeepGCNRTMTL,TASK_WEIGHT_OPTIONS
        from models import GCNModelWithEdgeAFPreadout
    try: authenticated=bool(wandb.Api(timeout=60).viewer)
    except Exception as exc: raise RuntimeError('W&B authentication preflight failed ('+type(exc).__name__+'); credentials omitted') from None
    if not authenticated: raise RuntimeError('W&B API authentication was not confirmed.')
    return {'status':'PASS','scope':'CPU imports and API authentication; no model training','backbone':backbone,
        'python':sys.version,'torch':torch.__version__,'dgl':dgl.__version__,'numpy':numpy.__version__,
        'pandas':pandas.__version__,'wandb':wandb.__version__,'wandb_authenticated':True}

def check_manifest(path,pagtn_root,deepgcn_root,output):
    manifest=json.loads(path.read_text())
    if manifest['schema']!=SCHEMA or manifest['protocol']!=PROTOCOL_TAG or len(manifest['runs'])!=270:
        raise RuntimeError('Selected final manifest schema/count differs.')
    if sha256(manifest['dataset'])!=DATASET_SHA256 or sha256(manifest['combined_split'])!=PRIMARY_SPLIT_SHA256:
        raise RuntimeError('Primary data/split differs from the frozen reference.')
    if sha256(manifest['tuning_inventory'])!=manifest['tuning_inventory_sha256']:
        raise RuntimeError('Finalized inventory changed.')
    for source,expected in manifest['source_files'].items():
        if sha256(source)!=expected: raise RuntimeError('Pinned runtime source changed: '+source)
    expected={(b,m,t,f,s) for b in ('pagtn','deepgcn') for m in ('mtl','stl')
              for t in ((None,) if m=='mtl' else INTERNAL_TASK_ORDER) for f in range(5) for s in FINAL_SEEDS}
    actual=set(); configs=set()
    for index,run in enumerate(manifest['runs']):
        if run['run_index']!=index: raise RuntimeError('Run index order changed.')
        key=(run['backbone'],run['mode'],run['task'],run['fold'],run['seed'])
        if key in actual: raise RuntimeError('Duplicated final fit.')
        actual.add(key)
        if sha256(run['run_config'])!=run['run_config_sha256']: raise RuntimeError('Selected config changed.')
        if run['run_config'] not in configs:
            load_selected_config(run['run_config']); configs.add(run['run_config'])
        command_for(manifest,run,pagtn_root,deepgcn_root,smoke=False)
        command_for(manifest,run,pagtn_root,deepgcn_root,smoke=True)
    if actual!=expected or len(configs)!=90: raise RuntimeError('Final run/config coverage differs.')
    for source in Path(__file__).parent.glob('*.py'): py_compile.compile(str(source),doraise=True)
    audit=output.with_name('inherited_nested_input_cache_audit.json')
    subprocess.run([sys.executable,str(pagtn_root/'src/nested_review_v1/preflight_inputs.py'),
        '--pagtn-root',str(pagtn_root),'--deepgcn-root',str(deepgcn_root),
        '--candidates',manifest['candidate_source'],'--output',str(audit)],check=True)
    inherited=json.loads(audit.read_text())
    if inherited['status']!='PASS': raise RuntimeError('Inherited data/cache audit did not pass.')
    payload={'status':'PASS','manifest_sha256':sha256(path),'fits':270,'selected_configurations':90,
        'input_cache_audit':str(audit),'input_cache_audit_sha256':sha256(audit),
        'same_original_inner_training_validation_test_partitions':True,'new_training_started':False}
    atomic_json(output,payload)
    return payload

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path);p.add_argument('--pagtn-root',type=Path,required=True)
    p.add_argument('--deepgcn-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--imports-only',action='store_true');p.add_argument('--backbone',choices=('pagtn','deepgcn'))
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.imports_only:
        if not a.backbone: p.error('--imports-only requires --backbone')
        payload=check_imports(a.backbone,a.pagtn_root.resolve(),a.deepgcn_root.resolve());atomic_json(a.output,payload)
    else:
        if not a.manifest: p.error('--manifest is required for final manifest preflight')
        payload=check_manifest(a.manifest.resolve(),a.pagtn_root.resolve(),a.deepgcn_root.resolve(),a.output.resolve())
    print(json.dumps(payload,indent=2))
