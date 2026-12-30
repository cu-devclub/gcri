#!/usr/bin/env python
"""Sequential matched pair in one GPU allocation, with bounded per-fit resumption."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from protocol import validate_manifest,sha256,atomic_json
from status import check_run

def execute(a):
    m=validate_manifest(a.manifest)
    runs=m['runs'][2*a.pair_index:2*a.pair_index+2]
    if len(runs)!=2 or {r['mode'] for r in runs}!={'mtl','stl'} or len({(r['holdout'],r['seed']) for r in runs})!=1:
        raise RuntimeError('Frozen pair inventory mismatch')
    started=time.monotonic();deadline=time.time()+a.rollover_seconds
    progress=None;progress_path=None
    if not a.dry_run:
        if os.name!='posix':raise RuntimeError('GPU pair execution requires Linux')
        import fcntl
        a.output_root.mkdir(parents=True,exist_ok=True)
        lock=(a.output_root/'PAIR_EXECUTION.lock').open('a+')
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        progress_path=a.output_root/('smoke' if a.smoke else 'real')/'pair_allocations'/f'pair_{a.pair_index}.json'
        progress=json.loads(progress_path.read_text()) if progress_path.exists() else {'manifest_sha256':sha256(a.manifest),'pair_index':a.pair_index,'allocations':[]}
        if progress['manifest_sha256']!=sha256(a.manifest):raise RuntimeError('Pair allocation identity mismatch')
        if all(check_run(a.manifest,a.output_root,r,a.smoke)['status']=='COMPLETE' for r in runs):return 0
        if len(progress['allocations'])>=a.max_allocations:raise RuntimeError('Bounded pair allocation budget exhausted')
        current={'allocation':len(progress['allocations'])+1,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),
                 'shared_rollover_seconds':a.rollover_seconds,'runs':{},'status':'RUNNING'}
        progress['allocations'].append(current);atomic_json(progress_path,progress)
    for r in runs:
        remaining=a.rollover_seconds-int(time.monotonic()-started)
        if not a.dry_run and check_run(a.manifest,a.output_root,r,a.smoke)['status']=='COMPLETE':
            current['runs'][str(r['run_index'])]='COMPLETE';atomic_json(progress_path,progress);continue
        if remaining<600 and not a.dry_run:
            current['runs'][str(r['run_index'])]='NOT_STARTED_IN_THIS_ALLOCATION';current['status']='ROLLOVER'
            atomic_json(progress_path,progress);return 75
        cmd=[sys.executable,str(Path(__file__).with_name('run_one.py')),'--manifest',str(a.manifest),
             '--run-index',str(r['run_index']),'--featurized-dir',str(a.featurized_dir),'--output-root',str(a.output_root),
             '--num-workers',str(a.num_workers),'--rollover-seconds',str(remaining),
             '--deadline-unix',str(deadline),'--max-allocations',str(a.max_allocations)]
        if a.smoke:cmd+=['--smoke']
        if a.dry_run:cmd+=['--dry-run']
        if a.wandb_entity:cmd+=['--wandb-entity',a.wandb_entity]
        result=subprocess.run(cmd)
        if progress is not None:
            current['runs'][str(r['run_index'])]='COMPLETE' if result.returncode==0 else ('ROLLOVER' if result.returncode==75 else 'FAILED')
            current['status']='ROLLOVER' if result.returncode==75 else ('FAILED' if result.returncode else 'RUNNING')
            atomic_json(progress_path,progress)
        if result.returncode:return result.returncode
    if progress is not None:current['status']='COMPLETE';atomic_json(progress_path,progress)
    return 0

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--pair-index',type=int,choices=range(6),required=True)
    p.add_argument('--featurized-dir',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--num-workers',type=int,default=4);p.add_argument('--rollover-seconds',type=int,default=25200)
    p.add_argument('--max-allocations',type=int,default=4);p.add_argument('--wandb-entity')
    p.add_argument('--smoke',action='store_true');p.add_argument('--dry-run',action='store_true')
    raise SystemExit(execute(p.parse_args()))
