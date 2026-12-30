#!/usr/bin/env python
"""Validate a fully frozen 90-study tuning inventory and write 270 fresh final fits."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
from protocol import (SCHEMA,PROTOCOL_TAG,DATASET_SHA256,PRIMARY_SPLIT_SHA256,
    CANDIDATE_SOURCE_SHA256,FINAL_SEEDS,INTERNAL_TASK_ORDER,TRAINING,atomic_json,sha256,run_key)

def validate_inventory(payload,candidates,candidate_hash):
    if isinstance(payload,dict) and (payload.get('action')!='finalize' or payload.get('incomplete') or payload.get('complete_study_count')!=90):
        raise RuntimeError('The global finalization inventory is not complete.')
    rows=payload if isinstance(payload,list) else payload.get('studies',payload.get('rows'))
    if not isinstance(rows,list) or len(rows)!=90: raise RuntimeError('Expected exactly 90 frozen model/fold studies.')
    expected={(b,m,f,t) for b in ('pagtn','deepgcn') for m in ('mtl','stl') for f in range(5)
              for t in ((None,) if m=='mtl' else INTERNAL_TASK_ORDER)}
    found=set()
    for row in rows:
        b=row['backbone'].lower(); m=row['mode'].lower(); f=int(row['fold']); t=row.get('task')
        identity=(b,m,f,t)
        if identity not in expected or identity in found: raise RuntimeError('Missing/duplicate/unknown study identity.')
        found.add(identity)
        counts=row['trial_counts']
        if not row.get('ready_to_freeze') or counts.get('COMPLETE')!=10 or any(counts.get(k,0) for k in ('RUNNING','WAITING','PRUNED')):
            raise RuntimeError(f'Study is not frozen with ten complete candidates: {identity}')
        by=row['states_by_candidate']
        if set(map(int,by))!=set(range(10)) or any(states.count('COMPLETE')!=1 or any(s in ('RUNNING','WAITING','PRUNED') for s in states) for states in by.values()):
            raise RuntimeError('Candidate-level completion inventory is incomplete.')
        if row['candidate_file_sha256']!=candidate_hash: raise RuntimeError('Frozen study references another candidate file.')
        cid=int(row['best_candidate_id'])
        if cid not in range(10) or not math.isfinite(float(row['best_value'])): raise RuntimeError('Invalid selected candidate/value.')
        params={k:v for k,v in candidates[b][cid].items() if k!='candidate_id' and not (m=='stl' and k=='task_weight_scheme')}
        if row['best_params']!=params: raise RuntimeError('Selected trial parameters differ from the selected candidate.')
    if found!=expected: raise RuntimeError('Frozen study coverage mismatch.')
    return rows

def prepare(pagtn_root,deepgcn_root,inventory,candidate_source,output):
    p=Path(pagtn_root).resolve(); d=Path(deepgcn_root).resolve(); output=Path(output).resolve()
    inventory=Path(inventory).resolve(); candidate_source=Path(candidate_source).resolve()
    if not (inventory.parent/'ALL_TUNING_FROZEN').is_file(): raise RuntimeError('Global tuning completion marker is absent.')
    if sha256(candidate_source)!=CANDIDATE_SOURCE_SHA256: raise RuntimeError('Unexpected candidate source.')
    candidates=json.loads(candidate_source.read_text(encoding='utf-8'))
    raw=json.loads(inventory.read_text(encoding='utf-8'))
    rows=validate_inventory(raw,candidates,sha256(candidate_source))
    dataset=p/'data/multi_task_8RI_NIST_midpolar_full.csv'
    combined=p/'data/splits/outer_test_cv_v1/mtl8_outer_test_k5_seed72.json'
    if sha256(dataset)!=DATASET_SHA256 or sha256(combined)!=PRIMARY_SPLIT_SHA256: raise RuntimeError('Primary data/split changed.')
    source_paths=list(Path(__file__).resolve().parent.glob('*.py'))
    required=(p/'src/multi_task/model.py',p/'src/multi_task/datamodule.py',
        p/'src/single_task/single_task_model_8task.py',p/'src/single_task/single_task_datamodule_8task.py',
        d/'src/gcri/gcri_data.py',d/'src/gcri_mtl/gcri_mtl.py',d/'src/upstream/models.py')
    sources={str(x):sha256(x) for x in (*source_paths,*required)}
    output.mkdir(parents=True,exist_ok=True)
    runs=[]; selections=[]
    for row in sorted(rows,key=lambda r:({'pagtn':0,'deepgcn':1}[r['backbone'].lower()],r['mode'],r.get('task') or '',int(r['fold']))):
        b=row['backbone'].lower(); m=row['mode'].lower(); f=int(row['fold']); t=row.get('task'); cid=int(row['best_candidate_id'])
        selected=dict(row['best_params'])
        weight=selected.get('task_weight_scheme') if m=='mtl' else None
        params={k:v for k,v in selected.items() if k not in ('task_weight_scheme','weight_decay','batch_size')}
        if b=='deepgcn': params.update(scheduler='CosineAnnealingWarmRestarts',scheduler_T0=200,loss='SmoothL1')
        else: params['loss']='MSE'
        csv_path=dataset if m=='mtl' else p/f'data/single-tasks-8task-full/{t}_single_task.csv'
        split=combined if m=='mtl' else p/f'data/splits/outer_test_cv_v1/single_tasks/{t}_outer_test_k5_seed72.json'
        split_data=json.loads(split.read_text(encoding='utf-8'))
        if m=='stl' and (split_data.get('single_task_csv_sha256')!=sha256(csv_path) or split_data.get('task')!=t):
            raise RuntimeError('Endpoint CSV/split provenance mismatch.')
        config_path=output/f'selections/{b}/{m}/{t or "ALL"}/fold_{f}.json'
        config={'schema':SCHEMA,'protocol_tag':PROTOCOL_TAG,'backbone':b,'mode':m,'task':t,'fold':f,
            'candidate_id':cid,'selected_params':selected,b:params,'task_weight_scheme':weight,
            'training':{**TRAINING,'mtl_task_weight_scheme':weight},'seeds':list(FINAL_SEEDS),
            'candidate_source':str(candidate_source),'candidate_source_sha256':sha256(candidate_source),
            'tuning_inventory':str(inventory),'tuning_inventory_sha256':sha256(inventory),
            'tuning_study':row['study_name'],'best_trial':row['best_trial'],'best_value':row['best_value'],
            'dataset':str(dataset),'dataset_sha256':DATASET_SHA256,'combined_split':str(combined),
            'combined_split_sha256':PRIMARY_SPLIT_SHA256,'csv':str(csv_path),'csv_sha256':sha256(csv_path),
            'split':str(split),'split_sha256':sha256(split),'source_files':sources,
            'final_manifest':str(output/'final_manifest.json')}
        if config_path.exists() and json.loads(config_path.read_text())!=config: raise RuntimeError('Existing selected config differs.')
        atomic_json(config_path,config); selections.append(config)
        for seed in FINAL_SEEDS:
            key=run_key(b,'primary',m,f,seed,t)
            target=t or 'ALL'
            artifact=output/f'runs/primary/{b}/{m}/{target}/fold_{f}/seed_{seed}'
            checkpoint=output/f'checkpoints/primary/{b}/{m}/{target}/fold_{f}/seed_{seed}'
            runs.append({'run_index':len(runs),'run_key':key,'backbone':b,'mode':m,'task':t,'fold':f,'seed':seed,
                'candidate_id':cid,'params':selected,'run_config':str(config_path),'run_config_sha256':sha256(config_path),
                'artifact_dir':str(artifact),'checkpoint_dir':str(checkpoint),'csv':str(csv_path),'split':str(split)})
    if len(runs)!=270 or len({r['run_key'] for r in runs})!=270: raise RuntimeError('Final run inventory mismatch.')
    payload={'schema':SCHEMA,'protocol':PROTOCOL_TAG,'dataset':str(dataset),'dataset_sha256':DATASET_SHA256,
        'combined_split':str(combined),'combined_split_sha256':PRIMARY_SPLIT_SHA256,
        'candidate_source':str(candidate_source),'candidate_source_sha256':sha256(candidate_source),
        'tuning_inventory':str(inventory),'tuning_inventory_sha256':sha256(inventory),
        'source_files':sources,'output_root':str(output),'seeds':list(FINAL_SEEDS),'runs':runs}
    dest=output/'final_manifest.json'
    if dest.exists() and json.loads(dest.read_text())!=payload: raise RuntimeError('Final manifest changed; use a separate namespace.')
    atomic_json(dest,payload)
    atomic_json(output/'PREFLIGHT_MANIFEST_PASS.json',{'status':'PASS','runs':270,'selections':90,'manifest_sha256':sha256(dest)})
    print(json.dumps({'status':'PASS','runs':270,'manifest':str(dest),'manifest_sha256':sha256(dest)},indent=2))
    return payload

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('pagtn-root','deepgcn-root','inventory','candidate-source','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    prepare(args.pagtn_root,args.deepgcn_root,args.inventory,args.candidate_source,args.output)
