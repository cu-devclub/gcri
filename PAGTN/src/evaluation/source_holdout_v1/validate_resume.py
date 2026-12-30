#!/usr/bin/env python
"""Read actual checkpoints on CPU before authorizing bounded interruption recovery."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from protocol import sha256,validate_manifest

def validate_resume(manifest,output_root,run,smoke=False):
    base=Path(output_root)/('smoke' if smoke else 'real');out=base/'runs'/run['run_key']
    last=base/'checkpoints'/run['run_key']/'last.ckpt'
    try:
        m=validate_manifest(manifest)
        identity={'manifest_sha256':sha256(manifest),'run':run,'smoke':smoke,'source_files':m['source_files']}
        attempts=out/'allocation_attempts.json'
        allocation=json.loads(attempts.read_text()) if attempts.exists() else {'attempts':[]}
        if allocation.get('hard_failure'):raise RuntimeError('Hard failure prohibits automatic recovery')
        if not last.exists():
            if not allocation['attempts']:
                return {'status':'NOT_STARTED','run_index':run['run_index'],'manifest_sha256':sha256(manifest),'proof':'no allocation attempt and no checkpoint'}
            if allocation['attempts'][-1]['status']=='NOT_STARTED':
                never=json.loads((out/'NOT_STARTED.json').read_text())
                if never['identity']==identity and never['training_started'] is False:
                    return {'status':'NOT_STARTED','run_index':run['run_index'],'manifest_sha256':sha256(manifest),'proof':'explicit pre-training deadline exit'}
            raise RuntimeError('Started allocation has no resumable checkpoint')
        import torch
        if json.loads((out/'resume_identity.json').read_text())!=identity:raise RuntimeError('On-disk resume identity mismatch')
        try:checkpoint=torch.load(last,map_location='cpu',weights_only=False)
        except TypeError:checkpoint=torch.load(last,map_location='cpu')
        if checkpoint.get('nested_final_identity')!=identity:raise RuntimeError('Checkpoint identity mismatch')
        rng=checkpoint.get('nested_final_rng',{})
        if set(rng)!={'python','numpy','torch','cuda','train_generator'}:raise RuntimeError('Incomplete explicit RNG state')
        if not checkpoint.get('optimizer_states') or not checkpoint.get('lr_schedulers') or not checkpoint.get('state_dict'):
            raise RuntimeError('Checkpoint lacks optimizer, scheduler or model state')
        epoch=int(checkpoint.get('epoch',-1));step=int(checkpoint.get('global_step',0))
        if epoch<0 or step<=0:raise RuntimeError('Checkpoint has no completed optimization progress')
        return {'status':'RESUMABLE','run_index':run['run_index'],'checkpoint':str(last),
                'checkpoint_sha256':sha256(last),'epoch_zero_based':epoch,'global_step':step,
                'identity_verified':True,'rng_verified':True,'optimizer_and_scheduler_verified':True}
    except (OSError,KeyError,ValueError,RuntimeError,ImportError) as e:
        return {'status':'INVALID','run_index':run['run_index'],'reason':str(e)}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output-root',type=Path,required=True);p.add_argument('--run-index',type=int,choices=range(12),required=True)
    p.add_argument('--smoke',action='store_true');a=p.parse_args();m=validate_manifest(a.manifest)
    result=validate_resume(a.manifest,a.output_root,m['runs'][a.run_index],a.smoke);print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['status']=='RESUMABLE' else 1)
