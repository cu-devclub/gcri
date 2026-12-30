#!/usr/bin/env python
"""Verify both arms of the single real canary pair before releasing other pairs."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import statistics
from protocol import sha256,atomic_json,validate_manifest
from status import check_run
from validate_resume import validate_resume

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True);p.add_argument('--pair-index',type=int,choices=(0,),default=0)
    p.add_argument('--allocation-seconds',type=int,default=28800);p.add_argument('--max-allocations',type=int,default=4)
    a=p.parse_args();m=validate_manifest(a.manifest);evidence=[]
    for run in m['runs'][:2]:
        state=check_run(a.manifest,a.output_root,run)
        if state['status']!='COMPLETE':raise RuntimeError('Canary pair not complete: '+str(state))
        resume=validate_resume(a.manifest,a.output_root,run)
        if resume['status']!='RESUMABLE':raise RuntimeError('Canary resumable checkpoint failed identity/RNG/optimizer checks: '+str(resume))
        out=a.output_root/'real'/'runs'/run['run_key'];metrics=json.loads((out/'metrics.json').read_text())
        epochs=[json.loads(line) for line in (out/'epoch_evidence.jsonl').read_text().splitlines() if line.strip()]
        if not epochs or any(not math.isfinite(e['epoch_seconds']) or e['epoch_seconds']<=0 or e['gpu_peak_bytes']<=0 for e in epochs):raise RuntimeError('Canary lacks finite positive completed GPU epoch evidence')
        if not 0<metrics['max_gpu_memory_allocated_bytes']<20*1024**3 or not metrics.get('wandb_url'):raise RuntimeError('Canary lacks online tracking or valid 20GiB GPU memory evidence')
        duration=statistics.median(e['epoch_seconds'] for e in epochs)
        estimate=duration*200
        if estimate>a.allocation_seconds*a.max_allocations:raise RuntimeError('Canary runtime projects beyond bounded recovery budget')
        evidence.append({'run_key':run['run_key'],'epochs_completed':metrics['epochs_completed'],
            'median_epoch_seconds':duration,'estimated_200_epoch_seconds':estimate,
            'max_gpu_memory_allocated_bytes':metrics['max_gpu_memory_allocated_bytes'],'wandb_url':metrics['wandb_url'],
            'best_checkpoint_sha256':metrics['best_checkpoint_sha256'],'resume_checkpoint_sha256':metrics['resume_checkpoint_sha256']})
    if sum(e['estimated_200_epoch_seconds'] for e in evidence)>a.max_allocations*25200:
        raise RuntimeError('Combined canary-pair runtime projects beyond bounded shared seven-hour recovery budget')
    report={'status':'PASS','manifest_sha256':sha256(a.manifest),'source_catalogue_sha256':m['source_catalogue_sha256'],'pair_index':0,'runs':evidence,
            'release_scope':'Remaining five pairs in one GPU lane only; existing-job drain controlled externally'}
    atomic_json(a.output_root/'CANARY_PASS.json',report);print(json.dumps(report,indent=2))
