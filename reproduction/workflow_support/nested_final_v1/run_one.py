#!/usr/bin/env python
"""Launch one registered selected final fit in its correct environment, or dry-run its command."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
from protocol import SCHEMA,PROTOCOL_TAG,sha256
from status import check_run

def command_for(manifest,run,pagtn_root,deepgcn_root,smoke=False,num_workers=4,rollover_seconds=25200):
    p=Path(pagtn_root).resolve(); d=Path(deepgcn_root).resolve(); base=Path(manifest['output_root'])
    code=Path(__file__).resolve().parent
    if smoke: base=base/'smoke'
    args=['--pagtn-root',str(p),'--run-config',run['run_config'],'--scheme','primary','--mode',run['mode'],
        '--fold',str(run['fold']),'--seed',str(run['seed']),'--split',run['split'],
        '--output-root',str(base/'runs'),'--checkpoint-root',str(base/'checkpoints'),
        '--wandb-dir',str(base/'wandb'),'--wandb-project','GCRI-Nested10-Final-V1-Smoke' if smoke else 'GCRI-Nested10-Final-V1',
        '--rollover-seconds',str(rollover_seconds)]
    if run['task'] is not None: args+=['--task',run['task']]
    if smoke: args+=['--max-epochs','1','--min-epochs','1','--patience','1','--run-suffix','_DISPOSABLE_SMOKE']
    if run['backbone']=='pagtn':
        feat=p/'data/featurized'/('multi_task_8RI_NIST_midpolar_full' if run['mode']=='mtl' else f'single-tasks/{run["task"]}_single_task')
        args+=['--csv',run['csv'],'--featurized-dir',str(feat),'--local-log-root',str(base/'local_logs'),
            '--num-workers',str(num_workers)]
        return [str(p/'venv/bin/python'),str(code/'train_pagtn_final.py'),*args]
    if run['backbone']=='deepgcn':
        args+=['--deepgcn-src',str(d/'src'),'--mtl-cache-root',str(d/'data/processed/gcri_mtl_graphs'),
               '--stl-cache-root',str(d/'data/processed/gcri_graphs'),'--device','cuda']
        return ['bash',str(d/'python.sh'),str(code/'train_deepgcn_final.py'),*args]
    raise RuntimeError('Unknown backbone.')

def execute(args):
    manifest=json.loads(args.manifest.read_text())
    if manifest['schema']!=SCHEMA or manifest['protocol']!=PROTOCOL_TAG or len(manifest['runs'])!=270:
        raise RuntimeError('Final manifest schema/coverage mismatch.')
    run=manifest['runs'][args.run_index]
    if run['run_index']!=args.run_index: raise RuntimeError('Final manifest row index mismatch.')
    command=command_for(manifest,run,args.pagtn_root,args.deepgcn_root,args.smoke,args.num_workers,args.rollover_seconds)
    if args.dry_run:
        print(json.dumps({'run_index':args.run_index,'run_key':run['run_key'],'smoke':args.smoke,'command':command},indent=2)); return 0
    if sha256(run['run_config'])!=run['run_config_sha256']: raise RuntimeError('Selected config checksum changed.')
    for source,expected in manifest['source_files'].items():
        if sha256(source)!=expected: raise RuntimeError('Pinned runtime/model source changed: '+source)
    state=check_run(manifest,run,args.smoke)
    if state['status']=='COMPLETE': print(json.dumps({'status':'ALREADY_COMPLETE','run_key':run['run_key']})); return 0
    if state['status']=='INVALID': raise RuntimeError('Existing completion artifact failed validation: '+state['reason'])
    directory=Path(run['artifact_dir'])
    if args.smoke: directory=Path(manifest['output_root'])/'smoke'/'runs'/directory.relative_to(Path(manifest['output_root'])/'runs')
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/'execution.lock').open('a+') as lock:
        import fcntl
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=subprocess.run(command,env=os.environ.copy())
        if result.returncode: return result.returncode
        after=check_run(manifest,run,args.smoke)
        if after['status']!='COMPLETE': raise RuntimeError('Trainer exited without verified complete artifacts: '+str(after))
    return 0

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True); parser.add_argument('--run-index',type=int,choices=range(270),required=True)
    parser.add_argument('--pagtn-root',type=Path,required=True); parser.add_argument('--deepgcn-root',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true'); parser.add_argument('--dry-run',action='store_true')
    parser.add_argument('--num-workers',type=int,default=4); parser.add_argument('--rollover-seconds',type=int,default=25200)
    raise SystemExit(execute(parser.parse_args()))
