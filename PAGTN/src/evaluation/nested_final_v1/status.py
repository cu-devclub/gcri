#!/usr/bin/env python
"""Read-only final-run status from complete, identity- and checksum-validated artifacts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from protocol import SCHEMA,PROTOCOL_TAG,sha256

def check_run(manifest,run,smoke=False):
    output=Path(manifest['output_root'])
    directory=Path(run['artifact_dir'])
    if smoke: directory=output/'smoke'/'runs'/directory.relative_to(output/'runs')
    metric_path=directory/'metrics.json'
    if not metric_path.exists(): return {'run_index':run['run_index'],'run_key':run['run_key'],'status':'INCOMPLETE','reason':'metrics absent'}
    try:
        metrics=json.loads(metric_path.read_text())
        expected_key=run['run_key']+('_DISPOSABLE_SMOKE' if smoke else '')
        expected_status='SMOKE_COMPLETE' if smoke else 'COMPLETE'
        if metrics['status']!=expected_status or metrics['protocol']!=PROTOCOL_TAG or metrics['run_key']!=expected_key:
            raise RuntimeError('Completion identity/status mismatch.')
        for field in ('backbone','mode','task','fold','seed','candidate_id'):
            if metrics[field]!=run[field]: raise RuntimeError('Run field differs: '+field)
        if metrics['selected_config_sha256']!=run['run_config_sha256'] or metrics['selected_params']!=run['params']:
            raise RuntimeError('Selected configuration/parameters differ.')
        if metrics['tuning_inventory_sha256']!=manifest['tuning_inventory_sha256'] or metrics['source_files']!=manifest['source_files']:
            raise RuntimeError('Selection/runtime provenance differs.')
        if metrics['wandb_mode']!='online' or not metrics.get('wandb_run_url'): raise RuntimeError('Online W&B evidence is absent.')
        if metrics['epochs_completed']<(1 if smoke else 50): raise RuntimeError('Completed epoch count is too small.')
        if not smoke and metrics.get('outer_test_evaluated') is not True: raise RuntimeError('Final outer evaluation is absent.')
        if smoke and metrics.get('outer_test_evaluated') is not False: raise RuntimeError('Smoke unexpectedly evaluated outer test.')
        for name in ('best_checkpoint','resume_checkpoint'):
            path=Path(metrics[name])
            if not path.is_file() or path.stat().st_size==0 or sha256(path)!=metrics[name+'_sha256']:
                raise RuntimeError('Missing or changed checkpoint: '+name)
        prediction=directory/('smoke_validation_predictions.csv' if smoke else 'outer_test_predictions.csv')
        if Path(metrics['prediction_file']).resolve()!=prediction.resolve() or sha256(prediction)!=metrics['prediction_sha256']:
            raise RuntimeError('Prediction path/checksum mismatch.')
        if sha256(directory/'config.json')!=metrics['config_file_sha256']: raise RuntimeError('Saved config checksum mismatch.')
        if run['mode']=='mtl' and not smoke:
            sidecar=directory/'outer_test_all_outputs.csv'
            if Path(metrics['all_outputs_prediction_file']).resolve()!=sidecar.resolve() or sha256(sidecar)!=metrics['all_outputs_prediction_sha256']:
                raise RuntimeError('MTL all-output sidecar is absent or changed.')
        if run['mode']=='mtl' and not smoke:
            path=directory/'outer_test_all_outputs.csv'
            if Path(metrics['all_outputs_prediction_file']).resolve()!=path.resolve() or sha256(path)!=metrics['all_outputs_prediction_sha256']:
                raise RuntimeError('Full MTL resource predictions are absent or changed.')
        return {'run_index':run['run_index'],'run_key':run['run_key'],'status':'COMPLETE','metrics':str(metric_path)}
    except Exception as exc:
        return {'run_index':run['run_index'],'run_key':run['run_key'],'status':'INVALID','reason':f'{type(exc).__name__}: {exc}'}

def summarize(path,smoke=False):
    path=Path(path); manifest=json.loads(path.read_text())
    if manifest['schema']!=SCHEMA or manifest['protocol']!=PROTOCOL_TAG or len(manifest['runs'])!=270:
        raise RuntimeError('Final manifest schema/coverage mismatch.')
    rows=[check_run(manifest,r,smoke) for r in manifest['runs']]
    complete=[r['run_index'] for r in rows if r['status']=='COMPLETE']
    invalid=[r for r in rows if r['status']=='INVALID']
    missing=[r['run_index'] for r in rows if r['status']=='INCOMPLETE']
    return {'protocol':PROTOCOL_TAG,'manifest_sha256':sha256(path),'total':270,
        'completed':len(complete),'complete_run_indexes':complete,'incomplete_run_indexes':missing,
        'invalid':invalid,'all_complete':len(complete)==270,'smoke':smoke}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True); parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args(); payload=summarize(args.manifest,args.smoke)
    if args.output: args.output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload,indent=2))
    if payload['invalid']: raise SystemExit(2)
