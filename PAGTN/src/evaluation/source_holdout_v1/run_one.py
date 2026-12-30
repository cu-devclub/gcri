#!/usr/bin/env python
"""Run one allocation only. Exit 75 requests bounded resubmission by the outer queue."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from protocol import TAG,sha256,atomic_json,validate_manifest
from status import check_run

def command(a):
    result=[sys.executable,str(Path(__file__).with_name('train_source_holdout.py')),
        '--manifest',str(a.manifest.resolve()),'--run-index',str(a.run_index),
        '--featurized-dir',str(a.featurized_dir.resolve()),'--output-root',str(a.output_root.resolve()),
        '--num-workers',str(a.num_workers),'--rollover-seconds',str(a.rollover_seconds)]
    if a.smoke:result.append('--smoke')
    if a.wandb_entity:result+=['--wandb-entity',a.wandb_entity]
    if a.deadline_unix:result+=['--deadline-unix',str(a.deadline_unix)]
    return result

def execute(a):
    m=validate_manifest(a.manifest);run=m['runs'][a.run_index];cmd=command(a)
    if a.dry_run:print(json.dumps({'run':run,'command':cmd},indent=2));return 0
    if os.name!='posix':raise RuntimeError('Research execution requires the Linux GPU environment; local preparation is CPU-only')
    state=check_run(a.manifest,a.output_root,run,a.smoke)
    if state['status']=='COMPLETE':print(json.dumps(state));return 0
    if state['status']=='INVALID':raise RuntimeError(str(state))
    root=a.output_root.resolve();root.mkdir(parents=True,exist_ok=True)
    if not a.smoke and a.run_index not in (0,1):
        gate=root/'CANARY_PASS.json'
        approved=json.loads(gate.read_text()) if gate.is_file() else {}
        if approved.get('status')!='PASS' or approved.get('manifest_sha256')!=sha256(a.manifest) or approved.get('source_catalogue_sha256')!=m['source_catalogue_sha256']:
            raise RuntimeError('Remaining fits require verified canary evidence for this manifest')
    import fcntl
    with (root/'SOURCE_GPU_SERIAL.lock').open('a+') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        state_dir=root/('smoke' if a.smoke else 'real')/'runs'/run['run_key'];state_dir.mkdir(parents=True,exist_ok=True)
        attempts_path=state_dir/'allocation_attempts.json'
        attempts=json.loads(attempts_path.read_text()) if attempts_path.exists() else {'attempts':[],'manifest_sha256':sha256(a.manifest)}
        if attempts['manifest_sha256']!=sha256(a.manifest):raise RuntimeError('Attempt inventory belongs to another manifest')
        if attempts.get('hard_failure'):raise RuntimeError('Earlier allocation failed; inspect failure and explicitly repair in a new namespace')
        if len(attempts['attempts'])>=a.max_allocations:raise RuntimeError('Bounded allocation budget exhausted')
        if attempts['attempts']:
            from validate_resume import validate_resume
            proof=validate_resume(a.manifest,a.output_root,run,a.smoke)
            if proof['status'] not in ('RESUMABLE','NOT_STARTED'):raise RuntimeError('Recovery lacks verified checkpoint or never-started proof: '+str(proof))
        attempt={'attempt':len(attempts['attempts'])+1,'slurm_job_id':os.environ.get('SLURM_JOB_ID'),'status':'RUNNING'}
        attempts['attempts'].append(attempt);atomic_json(attempts_path,attempts)
        result=subprocess.run(cmd,env=os.environ.copy());attempt['exit_code']=result.returncode
        if result.returncode==76:
            attempt['status']='NOT_STARTED';atomic_json(attempts_path,attempts);return 75
        if result.returncode==75:
            attempt['status']='ROLLOVER';atomic_json(attempts_path,attempts);return 75
        if result.returncode:
            attempt['status']='FAILED';attempts['hard_failure']=True;atomic_json(attempts_path,attempts);return result.returncode
        after=check_run(a.manifest,a.output_root,run,a.smoke)
        if after['status']!='COMPLETE':
            attempt['status']='INVALID_OUTPUT';attempts['hard_failure']=True;atomic_json(attempts_path,attempts)
            raise RuntimeError('Trainer exited without verified completion: '+str(after))
        attempt['status']='COMPLETE';atomic_json(attempts_path,attempts);return 0

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run-index',type=int,choices=range(12),required=True)
    p.add_argument('--featurized-dir',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--num-workers',type=int,default=4);p.add_argument('--rollover-seconds',type=int,default=25200)
    p.add_argument('--max-allocations',type=int,default=4);p.add_argument('--deadline-unix',type=float)
    p.add_argument('--wandb-entity');p.add_argument('--smoke',action='store_true');p.add_argument('--dry-run',action='store_true')
    raise SystemExit(execute(p.parse_args()))
