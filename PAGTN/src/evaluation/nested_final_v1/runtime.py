"""Runtime identity, checkpoint provenance and normalized prediction safeguards."""
from __future__ import annotations
import json
import math
from pathlib import Path
from protocol import PROTOCOL_TAG,INTERNAL_TASK_ORDER,DATASET_SHA256,PRIMARY_SPLIT_SHA256,sha256,atomic_json

def scientific_completion(completed_epochs,max_epochs,min_epochs,early_stop_epoch):
    return completed_epochs>=max_epochs or (completed_epochs>=min_epochs and early_stop_epoch>0)

def validate_run(config,args,backbone):
    if args.run_suffix not in ('','_DISPOSABLE_SMOKE'): raise RuntimeError('Unsupported run suffix.')
    if (config['backbone'],config['mode'],config['task'],config['fold'])!=(backbone,args.mode,args.task,args.fold):
        raise RuntimeError('CLI identity differs from the frozen selected configuration.')
    if args.seed not in config['seeds'] or args.scheme!='primary': raise RuntimeError('Final seed/scheme differs.')
    if sha256(args.split)!=config['split_sha256']: raise RuntimeError('CLI split differs from selected configuration.')
    if sha256(Path(config['csv']))!=config['csv_sha256']: raise RuntimeError('Final training dataset changed.')
    manifest_path=Path(config['final_manifest'])
    manifest=json.loads(manifest_path.read_text())
    if manifest['tuning_inventory_sha256']!=config['tuning_inventory_sha256'] or len(manifest['runs'])!=270:
        raise RuntimeError('Global frozen final manifest is absent or inconsistent.')
    matches=[r for r in manifest['runs'] if (r['backbone'],r['mode'],r['task'],r['fold'],r['seed'])==(backbone,args.mode,args.task,args.fold,args.seed)]
    if len(matches)!=1 or matches[0]['run_config_sha256']!=sha256(args.run_config):
        raise RuntimeError('Selected fit is not registered exactly once in final manifest.')
    target=args.task or 'ALL'
    relative=Path('primary')/backbone/args.mode/target/f'fold_{args.fold}'/f'seed_{args.seed}'
    actual_output=(args.output_root.resolve()/relative).resolve()
    actual_checkpoint=(args.checkpoint_root.resolve()/relative).resolve()
    if args.run_suffix:
        if 'smoke' not in args.output_root.resolve().parts or actual_output==Path(matches[0]['artifact_dir']).resolve():
            raise RuntimeError('Disposable smoke must use a separate smoke output namespace.')
        if 'smoke' not in args.checkpoint_root.resolve().parts: raise RuntimeError('Disposable smoke checkpoint namespace is not separate.')
    elif actual_output!=Path(matches[0]['artifact_dir']).resolve() or actual_checkpoint!=Path(matches[0]['checkpoint_dir']).resolve():
        raise RuntimeError('Output/checkpoint directory differs from the registered final fit.')
    training={'max_epochs':200,'min_epochs':50,'patience':30,'min_delta':0.001}
    overrides={name:getattr(args,name,None) for name in training}
    if any(v is not None and v!=training[k] for k,v in overrides.items()):
        if args.run_suffix!='_DISPOSABLE_SMOKE': raise RuntimeError('Epoch overrides are restricted to the disposable smoke namespace.')
    return matches[0]

def provenance(config,args,run_key):
    return {'protocol':PROTOCOL_TAG,'run_key':run_key,'candidate_id':config['candidate_id'],
        'selected_params':config['selected_params'],'selected_config_sha256':sha256(args.run_config),
        'tuning_inventory_sha256':config['tuning_inventory_sha256'],
        'final_manifest_sha256':sha256(Path(config['final_manifest'])),
        'source_files':config['source_files'],'csv_sha256':config['csv_sha256'],
        'split_sha256':config['split_sha256'],'row_id_space':'combined_source',
        'outer_test_used_for_selection':False,'initialization_seeded_before_model_construction':True}

def verify_or_write_identity(output_dir,config,args,key):
    payload=provenance(config,args,key)
    path=Path(output_dir)/'resume_identity.json'
    relative=Path('primary')/config['backbone']/config['mode']/(config['task'] or 'ALL')/f'fold_{config["fold"]}'/f'seed_{args.seed}'
    checkpoint_dir=args.checkpoint_root.resolve()/relative
    if not path.exists() and any(checkpoint_dir.glob('*')):
        raise RuntimeError('Orphaned checkpoint directory has no matching fit identity; refusing implicit reuse.')
    if path.exists() and json.loads(path.read_text())!=payload:
        raise RuntimeError('Resume directory belongs to another fit/selection/manifest/source revision.')
    atomic_json(path,payload)
    return payload

def normalize_predictions(frame,config,partition='outer_test'):
    import numpy as np
    import pandas as pd
    if sha256(Path(config['dataset']))!=DATASET_SHA256: raise RuntimeError('Combined source CSV changed.')
    combined=pd.read_csv(config['dataset']).reset_index(drop=True)
    if combined.inchi.duplicated().any(): raise RuntimeError('Combined molecular identities are not unique.')
    by_inchi={str(value):int(i) for i,value in enumerate(combined.inchi)}
    frame=frame.copy()
    frame['source_row_id']=frame.row_id.astype(int)
    frame['row_id']=frame.inchi.map(by_inchi)
    if frame.row_id.isna().any(): raise RuntimeError('Prediction molecular identity is absent from the combined source.')
    frame['row_id']=frame.row_id.astype(int)
    split=json.loads(Path(config['combined_split']).read_text())
    test_ids=set(split['folds'][config['fold']][partition+'_row_ids'])
    tasks=(config['task'],) if config['mode']=='stl' else INTERNAL_TASK_ORDER
    if set(frame.task)!=set(tasks): raise RuntimeError('Unexpected prediction endpoint coverage.')
    for task in tasks:
        sub=frame[frame.task==task]
        expected={i for i in test_ids if int(combined.iloc[i][task])==1}
        if sub.row_id.duplicated().any() or set(sub.row_id)!=expected:
            raise RuntimeError('Outer-test prediction rows differ from the frozen source assignments.')
        target=combined.loc[sub.row_id,task+'_value'].to_numpy(dtype=np.float32)
        if not np.allclose(sub.y_true.to_numpy(),target,rtol=0,atol=1e-6):
            raise RuntimeError('Prediction targets differ from original float32 RI labels.')
    if not np.isfinite(frame[['y_true','y_pred']].to_numpy()).all(): raise RuntimeError('Nonfinite prediction.')
    return frame

def finalize_metrics(payload,config,args,key,run):
    payload.update(provenance(config,args,key))
    smoke=args.run_suffix=='_DISPOSABLE_SMOKE'
    payload.update(status='SMOKE_COMPLETE' if smoke else 'COMPLETE',wandb_mode=run.settings.mode,wandb_run_id=run.id,wandb_run_url=run.url,
        runtime_scope='Recorded final-process training/evaluation runtime; cumulative optimization updates/epochs retained on resume',
        gpu_memory_scope='Peak allocated framework memory in the recorded final process',best_epoch_indexing='zero_based',best_epoch_index_base=0)
    for label in ('best_checkpoint','resume_checkpoint'):
        path=Path(payload[label])
        if not path.is_file() or path.stat().st_size==0: raise RuntimeError('Missing checkpoint: '+str(path))
        payload[label+'_sha256']=sha256(path)
    if payload['wandb_mode']!='online': raise RuntimeError('Final run was not tracked online.')
    if payload.get('epochs_completed',0)<(1 if smoke else 50): raise RuntimeError('Too few completed epochs for the selected final protocol.')
    payload['prediction_sha256']=sha256(Path(payload['prediction_file']))
    payload['config_file_sha256']=sha256(Path(payload['prediction_file']).parent/'config.json')
    if 'best_epoch' not in payload:
        import re
        match=re.search(r'epoch[=_-](\d+)',Path(payload['best_checkpoint']).name)
        if match: payload['best_epoch']=int(match.group(1))
    if smoke:
        payload['smoke_validation_endpoint_mae']=payload.pop('outer_test_endpoint_mae',{})
        payload['outer_test_evaluated']=False
    else: payload['outer_test_evaluated']=True
    return payload

def normalize_all_outputs(frame,config):
    import numpy as np
    import pandas as pd
    combined=pd.read_csv(config['dataset']).reset_index(drop=True)
    lookup={str(v):int(i) for i,v in enumerate(combined.inchi)}
    result=frame.copy(); result['source_row_id']=result.row_id.astype(int)
    result['row_id']=result.inchi.map(lookup)
    if result.row_id.isna().any(): raise RuntimeError('All-output identity is not in the combined source.')
    result['row_id']=result.row_id.astype(int)
    split=json.loads(Path(config['combined_split']).read_text())
    expected=set(split['folds'][config['fold']]['outer_test_row_ids'])
    if result.duplicated(['row_id','task']).any() or set(result.task)!=set(INTERNAL_TASK_ORDER):
        raise RuntimeError('All-output sidecar has duplicate or missing endpoints.')
    if not np.isfinite(result.y_pred.to_numpy()).all(): raise RuntimeError('All-output sidecar contains nonfinite predictions.')
    for task in INTERNAL_TASK_ORDER:
        part=result[result.task==task]
        if set(part.row_id)!=expected: raise RuntimeError('All-output sidecar does not cover every outer-test molecule.')
        observed=combined.loc[part.row_id,task].to_numpy(dtype=int)
        if not np.array_equal(part.observed.to_numpy(dtype=int),observed): raise RuntimeError('All-output availability flags differ.')
        truth=combined.loc[part.row_id,task+'_value'].to_numpy(dtype=np.float32)
        if not np.allclose(part.y_true.to_numpy()[observed==1],truth[observed==1],rtol=0,atol=1e-6):
            raise RuntimeError('Observed all-output targets differ.')
        if not part.y_true.isna().to_numpy()[observed==0].all(): raise RuntimeError('Unobserved sidecar targets must be missing.')
    return result

def augment_config(output_dir,config,args,key):
    path=Path(output_dir)/'config.json'
    payload=json.loads(path.read_text())
    payload.update(provenance(config,args,key))
    atomic_json(path,payload)
