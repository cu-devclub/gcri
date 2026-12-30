"""Fail-closed artifact verification, usable before any research fit exists."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from protocol import TAG,sha256,read_csv,validate_manifest

def check_run(manifest,output_root,run,smoke=False):
    manifest=Path(manifest);root=Path(output_root)/('smoke' if smoke else 'real')/'runs'/run['run_key']
    metric=root/'metrics.json'
    if not metric.is_file():return {'status':'INCOMPLETE','run_key':run['run_key']}
    try:
        m=json.loads(metric.read_text());identity=json.loads((root/'resume_identity.json').read_text())
        if m.get('status')!=('SMOKE_COMPLETE' if smoke else 'COMPLETE') or m.get('protocol')!=TAG:
            raise RuntimeError('Completion status/protocol mismatch')
        for k in ('run_key','holdout','mode','seed','task','evaluation_task'):
            if m.get(k)!=run.get(k):raise RuntimeError('Completion run identity mismatch: '+k)
        if m['manifest_sha256']!=sha256(manifest) or identity['manifest_sha256']!=sha256(manifest):
            raise RuntimeError('Completion belongs to another manifest')
        if identity['run']!=run or identity['smoke']!=smoke:raise RuntimeError('Resume identity mismatch')
        for field in ('best_checkpoint','resume_checkpoint','prediction_file'):
            p=Path(m[field]);digest=m['prediction_sha256' if field=='prediction_file' else field+'_sha256']
            if not p.is_file() or sha256(p)!=digest:raise RuntimeError('Missing or changed '+field)
        if sha256(root/'config.json')!=m['config_sha256']:raise RuntimeError('Config changed')
        if m['wandb_mode']!='online' or m['outer_test_evaluated']==smoke:raise RuntimeError('W&B/evaluation scope mismatch')
        if m['epochs_completed']<(1 if smoke else 50) or not math.isfinite(m['best_inner_validation_mae']):
            raise RuntimeError('Incomplete fit or nonfinite selected checkpoint')
        predictions=read_csv(m['prediction_file'])
        if len(predictions)!=m['prediction_count'] or not predictions:raise RuntimeError('Prediction count mismatch')
        if len({(r['row_id'],r['task']) for r in predictions})!=len(predictions):raise RuntimeError('Duplicate predictions')
        for r in predictions:
            if not all(math.isfinite(float(r[k])) for k in ('y_true','y_pred','absolute_error')):raise RuntimeError('Nonfinite prediction')
            if r['mode']!=run['mode'] or int(r['seed'])!=run['seed']:raise RuntimeError('Prediction identity mismatch')
        frozen=json.loads(manifest.read_text());entry=frozen['holdouts'][run['holdout']]
        rows={int(r['row_id']):r for r in read_csv(manifest.parent/entry['matrix'])}
        split=json.loads((manifest.parent/entry['split']).read_text())
        ids=split['validation_row_ids'] if smoke else split['test_row_ids']
        tasks=tuple(frozen['holdouts'][run['holdout']]['spec']['task'] for _ in [0]) if run['mode']=='stl' else tuple(split['task_order'])
        expected={(i,t) for i in ids for t in tasks if int(rows[i][t])}
        if {(int(r['row_id']),r['task']) for r in predictions}!=expected:raise RuntimeError('Prediction coverage differs from frozen split')
        for r in predictions:
            source=rows[int(r['row_id'])]
            if r['inchi']!=source['inchi'] or not math.isclose(float(r['y_true']),float(source[r['task']+'_value']),rel_tol=0,abs_tol=1e-8):
                raise RuntimeError('Prediction target/identity differs from frozen matrix')
        if smoke and (root/'source_holdout_predictions.csv').exists():raise RuntimeError('Disposable smoke unexpectedly exported test predictions')
        return {'status':'COMPLETE','run_key':run['run_key'],'metrics':str(metric),'epochs':m['epochs_completed'],
                'expected_prediction_count':len(expected),'run_index':run['run_index']}
    except (OSError,KeyError,ValueError,RuntimeError) as e:return {'status':'INVALID','run_key':run['run_key'],'reason':str(e)}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--smoke',action='store_true');p.add_argument('--verify-resume',action='store_true');a=p.parse_args();m=validate_manifest(a.manifest)
    states=[check_run(a.manifest,a.output_root,r,a.smoke) for r in m['runs']]
    recoverable=[];not_started=[]
    for i,state in enumerate(states):
        state['run_index']=i
        state.setdefault('expected_prediction_count',m['holdouts'][m['runs'][i]['holdout']]['spec']['test_labels'] if not a.smoke else None)
        root=a.output_root/('smoke' if a.smoke else 'real')/'runs'/m['runs'][i]['run_key']
        attempts=root/'allocation_attempts.json'
        if attempts.exists():state['allocation_attempts']=json.loads(attempts.read_text())
        if a.verify_resume and state['status']=='INCOMPLETE':
            from validate_resume import validate_resume
            proof=validate_resume(a.manifest,a.output_root,m['runs'][i],a.smoke)
            state['resume_proof']=proof
            if proof['status']=='RESUMABLE':recoverable.append(i)
            elif proof['status']=='NOT_STARTED':not_started.append(i)
            elif proof['status']=='INVALID':state.update(status='INVALID',reason=proof['reason'])
    complete_indexes=[i for i,s in enumerate(states) if s['status']=='COMPLETE']
    complete_pairs=[p for p in range(6) if 2*p in complete_indexes and 2*p+1 in complete_indexes]
    print(json.dumps({'complete':len(complete_indexes),'complete_all':len(complete_indexes)==12,'complete_indexes':complete_indexes,
        'complete_pairs':complete_pairs,'recoverable_indexes':recoverable,'not_started_indexes':not_started,'manifest_sha256':sha256(a.manifest),
        'source_catalogue_sha256':m['source_catalogue_sha256'],
        'invalid':sum(s['status']=='INVALID' for s in states),'invalid_indexes':[i for i,s in enumerate(states) if s['status']=='INVALID'],'runs':states},indent=2))
    raise SystemExit(1 if any(s['status']=='INVALID' for s in states) else 0)
