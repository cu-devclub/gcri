#!/usr/bin/env python
"""Serial, resumable RF nested tuning, frozen final refits and OOF aggregation."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sqlite3
import sys
import time

from protocol import (DISPLAY, FINAL_SEEDS, REPRESENTATIONS, SCHEMA, SEED, TAG, TASKS,
                      TARGET_COMPLETE, atomic_json, canonical, connect, definition,
                      object_sha, sha256)

STOP = False

def now():
    return datetime.now(timezone.utc).isoformat()

def request_stop(signum, frame):
    global STOP
    STOP = True
    print(f'Signal {signum}: checkpointing after the current tree chunk.', flush=True)

@contextmanager
def lane_lock(output: Path):
    path = output / 'serial_lane.lock'
    handle = path.open('a+')
    try:
        if os.name == 'nt':
            import msvcrt
            handle.seek(0); handle.write(' '); handle.flush(); handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        handle.close()

def load_definition(output: Path):
    frozen = json.loads((output / 'protocol.json').read_text())
    if frozen != definition():
        raise RuntimeError('Frozen protocol differs from this implementation; use a new namespace.')
    return frozen

def check_environment(output: Path, threads: int):
    import joblib
    import numpy as np
    import pandas as pd
    import rdkit
    import sklearn
    import wandb
    frozen = load_definition(output)
    complete = json.loads((output / 'FEATURES_COMPLETE.json').read_text())
    if complete['status'] != 'PASS':
        raise RuntimeError('Feature cache is not complete.')
    feature_definition=json.loads((output/'features_definition.json').read_text())
    inputs=json.loads((output/'input_manifest.json').read_text())
    if (complete['definition_sha256']!=sha256(output/'features_definition.json') or
        feature_definition['input_manifest_sha256']!=sha256(output/'input_manifest.json') or
        inputs['definition_sha256']!=object_sha(frozen)):
        raise RuntimeError('Feature/input/protocol definition chain is stale.')
    if sha256(Path(inputs['dataset']))!=inputs['dataset_sha256'] or sha256(Path(inputs['splits']))!=inputs['splits_sha256']:
        raise RuntimeError('Original source dataset or split changed.')
    for name,expected in inputs['source_sha256'].items():
        if sha256(Path(__file__).with_name(name))!=expected:
            raise RuntimeError('Prepared input-generation source changed.')
    with connect(output) as con:
        database_definition=con.execute("SELECT value FROM metadata WHERE key='definition_sha256'").fetchone()
    if database_definition is None or database_definition[0]!=object_sha(frozen):
        raise RuntimeError('Study database belongs to a different protocol.')
    for name, expected in complete['feature_sha256'].items():
        if sha256(output / name) != expected:
            raise RuntimeError(f'Feature cache provenance failed: {name}')
    source = {name:sha256(Path(__file__).with_name(name))
              for name in ('protocol.py','prepare_features.py','baseline_pipeline.py')}
    manifest = {'schema':SCHEMA, 'protocol_tag':TAG, 'source_sha256':source,
                'python':sys.version, 'numpy':np.__version__, 'pandas':pd.__version__,
                'sklearn':sklearn.__version__, 'rdkit':rdkit.__version__,
                'joblib':joblib.__version__, 'wandb':wandb.__version__,
                'features_complete_sha256':sha256(output / 'FEATURES_COMPLETE.json'),
                'protocol_sha256':sha256(output / 'protocol.json'),
                'retention':'Keep all metrics/configs/validation predictions; incomplete fit checkpoints; all final models. Discard completed tuning forests.',
                'threads_engineering_default':threads,
                'checkpoint_tree_chunk':64}
    # Threads are an engineering setting; preserve the initial value as context,
    # and record the actual value per fit rather than blocking recovery on it.
    dest = output / 'training_manifest.json'
    if dest.exists():
        old = json.loads(dest.read_text())
        for key in manifest:
            if key != 'threads_engineering_default' and manifest[key] != old[key]:
                raise RuntimeError(f'Training provenance changed ({key}); use a new namespace.')
        return old
    atomic_json(dest,manifest)
    return manifest

def ready(rows) -> bool:
    import math
    return (len(rows)==TARGET_COMPLETE and {int(r['candidate_id']) for r in rows}==set(range(TARGET_COMPLETE))
            and all(r['status']=='COMPLETE' and r['value'] is not None and math.isfinite(r['value']) for r in rows))

def freeze(output: Path):
    frozen = load_definition(output)
    selections = []
    with connect(output) as con:
        studies = con.execute('SELECT * FROM studies ORDER BY study_id').fetchall()
        if len(studies)!=80:
            raise RuntimeError('Expected 80 endpoint/representation/fold studies.')
        for study in studies:
            rows = con.execute("SELECT * FROM fits WHERE study_id=? AND stage='tuning' ORDER BY candidate_id",
                               (study['study_id'],)).fetchall()
            if not ready(rows):
                raise RuntimeError(f"{study['study_id']}: requires 30 COMPLETE distinct candidates and no running/waiting/failed candidate.")
            chosen = min(rows,key=lambda r:(r['value'],r['candidate_id']))
            for row in rows:
                metrics_path=Path(row['artifact_dir'])/'metrics.json'
                metrics=json.loads(metrics_path.read_text())
                if metrics['status']!='COMPLETE' or metrics['fit_key']!=row['fit_key'] or abs(metrics['validation_mae']-row['value'])>1e-10:
                    raise RuntimeError('Candidate metrics/SQLite mismatch.')
            cid=int(chosen['candidate_id'])
            if study['selected_candidate'] is not None and study['selected_candidate']!=cid:
                raise RuntimeError('A previously frozen selection changed.')
            con.execute('UPDATE studies SET selected_candidate=?,frozen_at=COALESCE(frozen_at,?) WHERE study_id=?',
                        (cid,now(),study['study_id']))
            selections.append(dict(study_id=study['study_id'],representation=study['representation'],
                task=study['task'],fold=study['fold'],candidate_id=cid,validation_mae=chosen['value'],
                params=frozen['candidates'][cid]))
            for seed in FINAL_SEEDS:
                key=f"{study['study_id']}_C{cid:02d}_FINAL_S{seed}"
                con.execute('INSERT OR IGNORE INTO fits(fit_key,study_id,stage,candidate_id,seed,status) VALUES(?,?,?,?,?,?)',
                            (key,study['study_id'],'final',cid,seed,'WAITING'))
    payload={'schema':SCHEMA,'status':'ALL_TUNING_FROZEN','selections':selections,
             'protocol_sha256':sha256(output/'protocol.json'),
             'training_manifest_sha256':sha256(output/'training_manifest.json')}
    dest=output/'ALL_TUNING_FROZEN.json'
    if dest.exists() and json.loads(dest.read_text())!=payload:
        raise RuntimeError('Frozen inventory content changed.')
    atomic_json(dest,payload)
    print(json.dumps({'status':'ALL_TUNING_FROZEN','studies':80,'final_fits':240}),flush=True)
    return payload

def verify_frozen(output: Path):
    payload=json.loads((output/'ALL_TUNING_FROZEN.json').read_text())
    if (payload['status']!='ALL_TUNING_FROZEN' or
        payload['protocol_sha256']!=sha256(output/'protocol.json') or
        payload['training_manifest_sha256']!=sha256(output/'training_manifest.json')):
        raise RuntimeError('Frozen inventory provenance changed.')
    manifest=json.loads((output/'training_manifest.json').read_text())
    for name,expected in manifest.get('source_sha256',{}).items():
        if sha256(Path(__file__).with_name(name))!=expected:
            raise RuntimeError('Training source changed after selection.')
    selections=payload['selections']
    if len(selections)!=80 or len({x['study_id'] for x in selections})!=80:
        raise RuntimeError('Frozen inventory requires 80 distinct selections.')
    with connect(output) as con:
        for selected in selections:
            study=con.execute('SELECT * FROM studies WHERE study_id=?',(selected['study_id'],)).fetchone()
            if study is None or study['selected_candidate']!=selected['candidate_id']:
                raise RuntimeError('Database selection differs from frozen inventory.')
            rows=con.execute("SELECT * FROM fits WHERE study_id=? AND stage='tuning'",(study['study_id'],)).fetchall()
            if not ready(rows): raise RuntimeError('Frozen study no longer contains 30 COMPLETE candidates.')
            chosen=min(rows,key=lambda r:(r['value'],r['candidate_id']))
            if chosen['candidate_id']!=selected['candidate_id'] or abs(chosen['value']-selected['validation_mae'])>1e-10:
                raise RuntimeError('Frozen candidate no longer matches validation-only selection.')
    return payload

def status(output: Path):
    with connect(output) as con:
        states={stage:dict(con.execute('SELECT status,COUNT(*) FROM fits WHERE stage=? GROUP BY status',(stage,)).fetchall())
                for stage in ('tuning','final')}
        nstudies=con.execute('SELECT COUNT(*) FROM studies').fetchone()[0]
        nfrozen=con.execute('SELECT COUNT(*) FROM studies WHERE selected_candidate IS NOT NULL').fetchone()[0]
    payload={'protocol':TAG,'studies':nstudies,'frozen_studies':nfrozen,'states':states,
             'features_complete':(output/'FEATURES_COMPLETE.json').exists(),
             'all_tuning_frozen':(output/'ALL_TUNING_FROZEN.json').exists(),
             'aggregation_complete':(output/'AGGREGATION_COMPLETE.json').exists()}
    print(json.dumps(payload,indent=2),flush=True)
    return payload

def claim(output: Path, args):
    conditions=["f.status IN ('RUNNING','WAITING')"]
    values=[]
    if not (output/'ALL_TUNING_FROZEN.json').exists():
        conditions.append("f.stage='tuning'")
    if args.stage!='all': conditions.append('f.stage=?'); values.append(args.stage)
    for column,value in (('s.representation',args.representation),('s.task',args.task),
                         ('s.fold',args.fold),('f.candidate_id',args.candidate_id)):
        if value is not None: conditions.append(column+'=?'); values.append(value)
    sql=('SELECT f.*,s.representation,s.task,s.fold FROM fits f JOIN studies s USING(study_id) WHERE '
         +' AND '.join(conditions)+" ORDER BY CASE f.status WHEN 'RUNNING' THEN 0 ELSE 1 END, f.stage DESC, f.candidate_id, s.representation, s.task, s.fold, f.seed LIMIT 1")
    with connect(output) as con:
        con.execute('BEGIN IMMEDIATE')
        row=con.execute(sql,values).fetchone()
        if row is None: return None
        row=dict(row)
        attempt=row['attempt']+1
        if row['status']=='RUNNING' and row['attempt']:
            con.execute("UPDATE attempts SET status='INTERRUPTED',finished_at=? WHERE fit_key=? AND attempt=? AND status='RUNNING'",
                        (now(),row['fit_key'],row['attempt']))
        directory=output/'fits'/row['fit_key']
        con.execute("UPDATE fits SET status='RUNNING',attempt=?,artifact_dir=?,updated_at=?,error=NULL WHERE fit_key=?",
                    (attempt,str(directory),now(),row['fit_key']))
        con.execute('INSERT INTO attempts(fit_key,attempt,started_at,status) VALUES(?,?,?,?)',
                    (row['fit_key'],attempt,now(),'RUNNING'))
        row.update(attempt=attempt,artifact_dir=str(directory))
    return row

def record_state(output: Path,row:dict,state:str,value=None,error=None):
    with connect(output) as con:
        con.execute('UPDATE fits SET status=?,value=COALESCE(?,value),updated_at=?,error=? WHERE fit_key=?',
                    (state,value,now(),error,row['fit_key']))
        con.execute('UPDATE attempts SET status=?,finished_at=?,error=? WHERE fit_key=? AND attempt=?',
                    (state,now(),error,row['fit_key'],row['attempt']))

def reset_failed(output: Path):
    with connect(output) as con:
        count=con.execute("SELECT COUNT(*) FROM fits WHERE status='FAIL'").fetchone()[0]
        con.execute("UPDATE fits SET status='WAITING',error=NULL WHERE status='FAIL'")
    print(json.dumps({'failed_fits_requeued':count,'attempt_history_preserved':True}))

def atomic_joblib(path:Path,payload,compress=1):
    import joblib
    temp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    joblib.dump(payload,temp,compress=compress)
    os.replace(temp,path)

def data_for_fit(output:Path,row:dict):
    import numpy as np
    from sklearn.impute import SimpleImputer
    meta=json.loads((output/'input_manifest.json').read_text())
    if sha256(Path(meta['splits']))!=meta['splits_sha256']:
        raise RuntimeError('Source nested split changed.')
    split=json.loads(Path(meta['splits']).read_text())['folds'][row['fold']]
    y=np.load(output/'targets.npy',mmap_mode='r')
    mask=np.load(output/'availability.npy',mmap_mode='r')
    j=TASKS.index(row['task'])
    rows={p:np.asarray([i for i in split[p+'_row_ids'] if mask[i,j]],dtype=np.int64)
          for p in ('inner_train','inner_val')}
    x=np.load(output/f"{row['representation']}.npy",mmap_mode='r')
    train=np.array(x[rows['inner_train']],dtype=np.float32)
    val=np.array(x[rows['inner_val']],dtype=np.float32)
    transformer=None
    if row['representation']=='rdkit2d':
        if np.isinf(train).any() or np.isinf(val).any():
            raise RuntimeError('Infinite descriptor cache values.')
        transformer=SimpleImputer(strategy='median',keep_empty_features=True)
        train=transformer.fit_transform(train)
        val=transformer.transform(val)
    if not np.isfinite(train).all() or not np.isfinite(val).all():
        raise RuntimeError('Training/validation features remain nonfinite.')
    result={'train_x':train,'train_y':np.asarray(y[rows['inner_train'],j],dtype=np.float64),
            'val_x':val,'val_y':np.asarray(y[rows['inner_val'],j],dtype=np.float64),
            'rows':rows,'transformer':transformer,'feature_count':train.shape[1]}
    if row['stage']=='final':
        if not (output/'ALL_TUNING_FROZEN.json').exists():
            raise RuntimeError('Outer-test access before all tuning has frozen.')
        ids=np.asarray([i for i in split['outer_test_row_ids'] if mask[i,j]],dtype=np.int64)
        test=np.array(x[ids],dtype=np.float32)
        if transformer is not None: test=transformer.transform(test)
        if not np.isfinite(test).all(): raise RuntimeError('Test features remain nonfinite.')
        result.update(test_x=test,test_y=np.asarray(y[ids,j],dtype=np.float64),test_rows=ids)
    return result

def fit_one(output:Path,row:dict,args,deadline:float|None):
    import joblib
    import numpy as np
    import pandas as pd
    import wandb
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import mean_absolute_error
    frozen=load_definition(output)
    params={k:v for k,v in frozen['candidates'][row['candidate_id']].items() if k!='candidate_id'}
    directory=Path(row['artifact_dir']); directory.mkdir(parents=True,exist_ok=True)
    identity={**{k:row[k] for k in ('fit_key','study_id','stage','candidate_id','seed','representation','task','fold')},
              'protocol_tag':TAG,'params':params,'training_manifest_sha256':sha256(output/'training_manifest.json'),
              'input_manifest_sha256':sha256(output/'input_manifest.json')}
    config_path=directory/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=identity:
        raise RuntimeError('Fit provenance differs from existing artifacts.')
    atomic_json(config_path,identity)
    # Explicit online mode: fail before fitting when online tracking cannot initialize.
    run=wandb.init(project=args.wandb_project,entity=args.wandb_entity,mode='online',
        id=object_sha(row['fit_key'])[:24],resume='allow',name=row['fit_key'],
        group=row['study_id'],job_type='nested-rf-'+row['stage'],
        dir=str(output/'wandb'),config={**identity,'threads':args.threads},
        settings=wandb.Settings(init_timeout=120))
    if run is None or getattr(run.settings,'mode',None)!='online':
        if run is not None: run.finish(exit_code=1)
        raise RuntimeError('Online W&B run was not established; no model fit performed.')
    started=time.monotonic(); checkpoint=directory/'partial_forest.joblib'
    cumulative_seconds=0.0
    runtime_progress=directory/'runtime_progress.json'
    try:
        data=data_for_fit(output,row)
        if checkpoint.exists():
            saved=joblib.load(checkpoint)
            if saved['identity_sha256']!=object_sha(identity):
                raise RuntimeError('Partial forest provenance mismatch.')
            model=saved['model']; cumulative_seconds=float(saved['runtime_seconds'])
            if runtime_progress.exists():
                progress=json.loads(runtime_progress.read_text())
                if progress['trees_completed']==len(model.estimators_):
                    cumulative_seconds=float(progress['runtime_seconds'])
            # Recomputed preprocessing must match the saved train-only transform.
            if saved['transformer'] is not None:
                if not np.array_equal(saved['transformer'].statistics_,data['transformer'].statistics_,equal_nan=True):
                    raise RuntimeError('Resumed preprocessing statistics changed.')
            model.n_jobs=args.threads
        else:
            model=RandomForestRegressor(**{**params,'n_estimators':0},random_state=row['seed'],
                                        n_jobs=args.threads,warm_start=True)
        done=len(getattr(model,'estimators_',[])); target=params['n_estimators']
        while done<target:
            if STOP or (deadline is not None and time.monotonic()>=deadline):
                record_state(output,row,'WAITING')
                run.summary['status']='CHECKPOINTED'; run.finish()
                return False
            model.n_estimators=min(done+64,target)
            chunk_started=time.monotonic()
            model.fit(data['train_x'],data['train_y'])
            done=len(model.estimators_)
            runtime=cumulative_seconds+time.monotonic()-started
            if done<target:
                atomic_joblib(checkpoint,{'identity_sha256':object_sha(identity),'model':model,
                    'transformer':data['transformer'],'runtime_seconds':runtime})
                atomic_json(runtime_progress,{'trees_completed':done,
                    'runtime_seconds':cumulative_seconds+time.monotonic()-started})
            run.log({'trees_completed':done,'trees_target':target,'chunk_seconds':time.monotonic()-chunk_started,
                     'elapsed_fit_seconds_cumulative':runtime})
            print(json.dumps({'fit_key':row['fit_key'],'trees_completed':done,'trees_target':target,
                              'seconds_this_process':round(time.monotonic()-started,2)}),flush=True)
            if done<target and (STOP or (deadline is not None and time.monotonic()+2*(time.monotonic()-chunk_started)>=deadline)):
                record_state(output,row,'WAITING')
                run.summary['status']='CHECKPOINTED'; run.finish()
                return False
        predicted=model.predict(data['val_x'])
        val_mae=float(mean_absolute_error(data['val_y'],predicted))
        if not np.isfinite(val_mae): raise RuntimeError('Validation MAE is nonfinite.')
        pd.DataFrame({'row_id':data['rows']['inner_val'],'target':data['val_y'],'prediction':predicted}).to_csv(
            directory/'validation_predictions.csv',index=False)
        metrics={**identity,'status':'COMPLETE','validation_mae':val_mae,'trees_completed':done,
                 'train_observations':len(data['train_y']),'validation_observations':len(data['val_y']),
                 'features_after_imputation':data['feature_count'],'threads':args.threads,
                 'runtime_seconds_cumulative':cumulative_seconds+time.monotonic()-started,
                 'completed_at':now(),'stopping':'fixed candidate tree count; no early stopping',
                 'fit_config_sha256':sha256(config_path),
                 'wandb_mode':'online','wandb_run_id':run.id,'wandb_run_url':run.url}
        if row['stage']=='final':
            predicted_test=model.predict(data['test_x'])
            if not np.isfinite(predicted_test).all(): raise RuntimeError('Test prediction is nonfinite.')
            identities=pd.read_csv(output/'identities.csv').set_index('row_id')
            pd.DataFrame({'row_id':data['test_rows'],
                'inchi':identities.loc[data['test_rows'],'inchi'].tolist(),
                'representation':row['representation'],'task':row['task'],'fold':row['fold'],
                'seed':row['seed'],'target':data['test_y'],'prediction':predicted_test}).to_csv(
                    directory/'outer_test_predictions.csv',index=False)
            final_model=directory/'final_model.joblib'
            atomic_joblib(final_model,{'model':model,'transformer':data['transformer'],
                'identity':identity,'features_definition_sha256':sha256(output/'features_definition.json')},compress=3)
            metrics['model_sha256']=sha256(final_model)
            metrics['outer_test_mae']=float(mean_absolute_error(data['test_y'],predicted_test))
            metrics['test_observations']=len(data['test_y'])
        metrics['runtime_seconds_cumulative']=cumulative_seconds+time.monotonic()-started
        metrics['checkpoint_bytes']=checkpoint.stat().st_size if checkpoint.exists() else 0
        atomic_json(directory/'metrics.json',metrics)
        run.summary.update({'status':'COMPLETE','validation_mae':val_mae,'trees_completed':done,
                            'runtime_seconds_cumulative':metrics['runtime_seconds_cumulative']})
        if 'outer_test_mae' in metrics: run.summary['outer_test_mae']=metrics['outer_test_mae']
        run.finish()
        record_state(output,row,'COMPLETE',val_mae)
        if checkpoint.exists(): checkpoint.unlink()
        return True
    except BaseException as exc:
        record_state(output,row,'FAIL',error=f'{type(exc).__name__}: {str(exc)[:1000]}')
        run.summary['status']='FAIL'; run.finish(exit_code=1)
        raise

def run(output:Path,args):
    global STOP
    output=output.resolve()
    if args.threads<1: raise ValueError('threads must be positive')
    check_environment(output,args.threads)
    (output/'wandb').mkdir(exist_ok=True)
    for sig in (signal.SIGINT,signal.SIGTERM,getattr(signal,'SIGUSR1',None)):
        if sig is not None: signal.signal(sig,request_stop)
    deadline=time.monotonic()+args.time_budget_seconds if args.time_budget_seconds else None
    completed=0
    with lane_lock(output):
        if (output/'ALL_TUNING_FROZEN.json').exists(): verify_frozen(output)
        elif args.stage=='final': raise RuntimeError('Final fits require a verified frozen inventory first.')
        while not STOP and (args.max_fits is None or completed<args.max_fits):
            if deadline is not None and time.monotonic()>=deadline: break
            row=claim(output,args)
            if row is None:
                with connect(output) as con:
                    pending=con.execute("SELECT COUNT(*) FROM fits WHERE stage='tuning' AND status!='COMPLETE'").fetchone()[0]
                if args.stage=='all' and pending==0 and not (output/'ALL_TUNING_FROZEN.json').exists():
                    freeze(output)
                    verify_frozen(output)
                    continue
                break
            if not fit_one(output,row,args,deadline): break
            completed+=1
    with connect(output) as con:
        all_final=con.execute("SELECT COUNT(*) FROM fits WHERE stage='final' AND status='COMPLETE'").fetchone()[0]
    if args.stage=='all' and all_final==240: aggregate(output)
    print(json.dumps({'completed_fits_this_process':completed,'stop_requested':STOP}),flush=True)
    status(output)

def summarize_predictions(frame):
    """Average seeds per compound-endpoint first; keep folds as the five replicates."""
    import numpy as np
    import pandas as pd
    keys=['representation','task','fold','row_id']
    groups=frame.groupby(keys,sort=False)
    if not groups.seed.apply(lambda x:tuple(sorted(x))==FINAL_SEEDS).all():
        raise RuntimeError('Each final prediction requires all three distinct seeds exactly once.')
    if not groups.target.nunique().eq(1).all(): raise RuntimeError('Seed targets differ.')
    averaged=groups.agg(target=('target','first'),prediction=('prediction','mean'),inchi=('inchi','first')).reset_index()
    averaged['absolute_error']=(averaged.target-averaged.prediction).abs()
    endpoint_fold=averaged.groupby(['representation','task','fold']).agg(mae=('absolute_error','mean'),observations=('row_id','size')).reset_index()
    endpoint_summary=endpoint_fold.groupby(['representation','task']).agg(mae_mean=('mae','mean'),mae_sd=('mae','std'),folds=('fold','size')).reset_index()
    if not endpoint_summary.folds.eq(5).all(): raise RuntimeError('Every endpoint requires five outer-fold metrics.')
    macro=[]
    for (representation,fold),g in endpoint_fold.groupby(['representation','fold']):
        if set(g.task)!=set(TASKS): raise RuntimeError('Missing endpoint within macro fold.')
        six=g[~g.task.isin(['MP-KV','MP-VAN'])]
        macro.append(dict(representation=representation,fold=int(fold),macro_mae=float(g.mae.mean()),
                          six_macro_mae=float(six.mae.mean())))
    macro=pd.DataFrame(macro)
    overall=[]
    for representation,g in macro.groupby('representation'):
        observed=averaged[averaged.representation==representation]
        overall.append(dict(representation=representation,macro_mean=float(g.macro_mae.mean()),
            macro_sd=float(g.macro_mae.std(ddof=1)),six_macro_mean=float(g.six_macro_mae.mean()),
            six_macro_sd=float(g.six_macro_mae.std(ddof=1)),micro_mae=float(observed.absolute_error.mean()),
            observations=len(observed)))
    return averaged,endpoint_fold,endpoint_summary,macro,pd.DataFrame(overall)

def aggregate(output:Path):
    import numpy as np
    import pandas as pd
    frozen=verify_frozen(output)
    selected_by_study={item['study_id']:item['candidate_id'] for item in frozen['selections']}
    with connect(output) as con:
        fits=con.execute("SELECT f.*,s.representation,s.task,s.fold FROM fits f JOIN studies s USING(study_id) WHERE stage='final'").fetchall()
    if len(fits)!=240 or any(r['status']!='COMPLETE' for r in fits):
        raise RuntimeError('All 240 selected final fits must be complete before aggregation.')
    y=np.load(output/'targets.npy'); mask=np.load(output/'availability.npy')
    meta=json.loads((output/'input_manifest.json').read_text()); split=json.loads(Path(meta['splits']).read_text())
    identities=pd.read_csv(output/'identities.csv').set_index('row_id')
    chunks=[]
    for row in fits:
        if row['candidate_id']!=selected_by_study[row['study_id']]:
            raise RuntimeError('Final fit candidate differs from frozen selection.')
        directory=Path(row['artifact_dir'])
        metrics=json.loads((directory/'metrics.json').read_text())
        if metrics['fit_key']!=row['fit_key'] or metrics['status']!='COMPLETE': raise RuntimeError('Final metrics identity mismatch.')
        if sha256(directory/'final_model.joblib')!=metrics['model_sha256']: raise RuntimeError('Final model checksum failed.')
        p=pd.read_csv(directory/'outer_test_predictions.csv')
        j=TASKS.index(row['task'])
        expected={i for i in split['folds'][row['fold']]['outer_test_row_ids'] if mask[i,j]}
        if p.row_id.duplicated().any() or set(p.row_id)!=expected: raise RuntimeError('Incomplete or duplicate final OOF rows.')
        if any(not p[column].eq(row[column]).all() for column in ('representation','task','fold','seed')):
            raise RuntimeError('Final prediction identity mismatch.')
        if not np.allclose(p.target.to_numpy(),y[p.row_id.to_numpy(),j],rtol=0,atol=1e-6):
            raise RuntimeError('Prediction targets differ from source float32 targets.')
        if not p.inchi.eq(identities.loc[p.row_id,'inchi'].to_numpy()).all(): raise RuntimeError('Prediction molecular identities changed.')
        if not np.isfinite(p.prediction).all(): raise RuntimeError('Nonfinite prediction.')
        chunks.append(p)
    raw=pd.concat(chunks,ignore_index=True)
    artifacts=summarize_predictions(raw)
    if len(artifacts[0])!=2*int(mask.sum()): raise RuntimeError('Seed-averaged OOF coverage is incomplete.')
    dest=output/'results'; dest.mkdir(exist_ok=True)
    filenames=('seed_averaged_oof_predictions.csv','endpoint_fold_metrics.csv','endpoint_summary.csv',
               'macro_fold_metrics.csv','overall_summary.csv')
    for name,frame in zip(filenames,artifacts): frame.to_csv(dest/name,index=False)
    atomic_json(output/'AGGREGATION_COMPLETE.json',{'status':'PASS','protocol':TAG,'final_fits':240,
        'raw_prediction_rows':len(raw),'seed_averaged_rows':len(artifacts[0]),
        'result_sha256':{name:sha256(dest/name) for name in filenames},
        'seed_averaging':'predictions first; mean and sample SD across five fold MAEs'})
    print(artifacts[-1].to_json(orient='records',indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    for command in ('status','freeze','aggregate','reset-failed'):
        p=sub.add_parser(command); p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('run'); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--max-fits',type=int)
    p.add_argument('--time-budget-seconds',type=float)
    p.add_argument('--stage',choices=('tuning','final','all'),default='all')
    p.add_argument('--representation',choices=REPRESENTATIONS)
    p.add_argument('--task',choices=TASKS)
    p.add_argument('--fold',type=int,choices=range(5))
    p.add_argument('--candidate-id',type=int,choices=range(TARGET_COMPLETE))
    p.add_argument('--wandb-project',default='GCRI-Classical-Baselines-V1')
    p.add_argument('--wandb-entity')
    args=parser.parse_args()
    if args.command=='run': run(args.output,args)
    elif args.command=='status': status(args.output)
    elif args.command=='freeze': freeze(args.output)
    elif args.command=='aggregate': aggregate(args.output)
    elif args.command=='reset-failed': reset_failed(args.output)

if __name__=='__main__': main()
