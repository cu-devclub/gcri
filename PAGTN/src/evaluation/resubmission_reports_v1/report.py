#!/usr/bin/env python
"""Validate completed model runs and export evaluation summaries."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd

SCHEMA = 'gcri_resubmission_reports_v1'
DATASET_SHA = 'b5f49e832272322f70d3a3cd660a0d6b20482bca92193b5b023ca4af34ee697b'
SPLIT_SHA = '03683a03af54a787a98e71b378acc3f713a0543218f24b961a30570e12bbe8b0'
TASKS = ('NP-KV','SP-KV','MP-KV','P-KV','NP-VAN','SP-VAN','MP-VAN','P-VAN')
DISPLAY = dict(zip(TASKS, ('NP-K','SNP-K','MP-K','P-K','NP-VDK','SNP-VDK','MP-VDK','P-VDK')))
SEEDS = (72,172,272)
TOTAL_LABELS = 56952
LABELS = dict(zip(TASKS, (11049,406,78,3569,6294,32068,54,3434)))
SYSTEM_ORDER = ('pagtn_stl','pagtn_mtl','deepgcn_stl','deepgcn_mtl','rf_morgan','rf_rdkit2d')
SYSTEM_LABEL = {'pagtn_stl':'PAGTN STL','pagtn_mtl':'PAGTN MTL','deepgcn_stl':'DeepGCN--RT STL',
                'deepgcn_mtl':'DeepGCN--RT MTL','rf_morgan':'Morgan + RF','rf_rdkit2d':'RDKit 2D + RF'}

def now():
    return datetime.now(timezone.utc).isoformat()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

def object_sha(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def atomic_json(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    temp.replace(path)

def resolve_path(value, base):
    path=Path(value)
    return path if path.is_absolute() else Path(base)/path

def read_only_db(path):
    connection=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True,timeout=60)
    connection.row_factory=sqlite3.Row
    return connection

@contextmanager
def report_lock(output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    with (output/'report.lock').open('a+') as handle:
        if sys.platform=='win32':
            import msvcrt
            handle.write(' '); handle.flush(); handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

class Source:
    def __init__(self,dataset,splits,*,strict=True):
        self.dataset,self.splits=Path(dataset),Path(splits)
        self.dataset_path,self.split_path=self.dataset,self.splits
        self.dataset_sha,self.split_sha=sha(dataset),sha(splits)
        if strict:
            require(self.dataset_sha==DATASET_SHA,'Dataset differs from immutable reference.')
            require(self.split_sha==SPLIT_SHA,'Primary nested partitions differ from reference.')
        self.frame=pd.read_csv(dataset).reset_index(drop=True)
        self.split=read_json(splits)
        require(self.split['dataset_sha256']==self.dataset_sha,'Split/source dataset hash mismatch.')
        require(self.split['total_rows']==len(self.frame),'Split/source row count mismatch.')
        require(self.frame.inchi.notna().all() and not self.frame.inchi.duplicated().any(),'Molecular identities must be unique.')
        require(set(self.split['task_order'])==set(TASKS) and len(self.split['folds'])==5,'Task/fold definition changed.')
        if strict: require(len(self.frame)==45718,'Expected 45,718 molecular identities.')
        self.y=np.full((len(self.frame),8),np.nan,dtype=np.float32)
        self.mask=np.zeros(self.y.shape,dtype=bool)
        for j,task in enumerate(TASKS):
            require(self.frame[task].isin([0,1]).all(),f'{task}: nonbinary availability mask.')
            selected=self.frame[task].to_numpy()==1
            values=self.frame.loc[selected,task+'_value'].to_numpy(dtype=np.float32)
            require(np.isfinite(values).all(),f'{task}: observed targets not finite.')
            self.y[selected,j]=values; self.mask[:,j]=selected
            if strict: require(int(selected.sum())==LABELS[task],f'{task}: observed-label count changed.')
        self.total_labels=int(self.mask.sum())
        if strict: require(self.total_labels==TOTAL_LABELS,'Observed-label total changed.')
        all_test=[]; universe=set(range(len(self.frame)))
        for fold,entry in enumerate(self.split['folds']):
            require(int(entry.get('fold',fold))==fold,'Fold order changed.')
            parts={p:list(map(int,entry[p+'_row_ids'])) for p in ('inner_train','inner_val','outer_test')}
            sets={p:set(ids) for p,ids in parts.items()}
            require(all(len(parts[p])==len(sets[p]) for p in parts),'Duplicate molecular partition IDs.')
            require(set.union(*sets.values())==universe,'Molecular partitions do not cover the dataset.')
            require(not (sets['inner_train']&sets['inner_val'] or sets['inner_train']&sets['outer_test'] or sets['inner_val']&sets['outer_test']),'Molecular partitions overlap.')
            for part,ids in parts.items():
                counts={task:int(self.mask[ids,j].sum()) for j,task in enumerate(TASKS)}
                require(min(counts.values())>0,'An endpoint partition is empty.')
                if part+'_label_counts' in entry:
                    require(counts==entry[part+'_label_counts'],'Endpoint counts disagree with source manifest.')
            all_test.extend(parts['outer_test'])
        require(len(all_test)==len(self.frame) and set(all_test)==universe,'Each molecule must be tested once.')

    def expected(self,fold,tasks,part='outer_test'):
        pieces=[]
        ids=np.asarray(self.split['folds'][int(fold)][part+'_row_ids'],dtype=np.int64)
        for task in tasks:
            j=TASKS.index(task); rows=ids[self.mask[ids,j]]
            pieces.append(pd.DataFrame({'task':task,'row_id':rows,
                'inchi':self.frame.loc[rows,'inchi'].to_numpy(),
                'source_target':self.y[rows,j].astype(np.float64)}))
        return pd.concat(pieces,ignore_index=True)

    def validate_predictions(self,frame,fold,tasks,*,part='outer_test'):
        needed={'task','row_id','inchi','target','prediction'}
        require(needed<=set(frame),'Prediction CSV lacks required columns.')
        require(not frame[list(needed)].isna().any().any(),'Prediction CSV contains missing values.')
        require(set(frame.task)==set(tasks),'Prediction endpoint set differs from fit definition.')
        require(not frame.duplicated(['task','row_id']).any(),'Duplicate compound--endpoint predictions.')
        require(np.isfinite(frame.target).all() and np.isfinite(frame.prediction).all(),'Nonfinite predictions/targets.')
        expected=self.expected(fold,tasks,part)
        joined=expected.merge(frame,on=['task','row_id'],how='outer',validate='one_to_one',indicator=True,suffixes=('_source',''))
        require(joined['_merge'].eq('both').all(),'Incomplete or extra compound--endpoint coverage.')
        require(joined.inchi_source.eq(joined.inchi).all(),'Prediction molecular identities changed.')
        require(np.allclose(joined.target,joined.source_target,rtol=0,atol=1e-6),'Prediction targets differ from source float32 values.')
        return joined

def validate_online(metrics):
    require(metrics.get('wandb_mode')=='online','Final fit lacks verified online W&B metadata.')
    require(bool(metrics.get('wandb_run_id')),'Missing W&B run ID.')
    url=metrics.get('wandb_run_url',metrics.get('wandb_url',''))
    require(str(url).startswith('https://wandb.ai/'),'Missing verified W&B run URL.')

def verify_sources(training,code_root):
    recorded=training.get('source_files',training.get('source_sha256'))
    require(isinstance(recorded,dict) and recorded,'Missing training source hashes.')
    for name,expected in recorded.items():
        path=resolve_path(name,code_root)
        require(path.is_file() and sha(path)==expected,f'Training source hash mismatch: {name}')

def cost_record(metrics,system,fold,seed,task):
    if 'runtime_seconds_cumulative' in metrics:
        runtime=float(metrics['runtime_seconds_cumulative'])
        scope='recorded cumulative fit wall time; excludes allocation and tracking startup overhead'
    else:
        runtime=metrics.get('runtime_seconds',metrics.get('recorded_runtime_seconds'))
        require(runtime is not None,'Missing recorded fitting runtime.')
        runtime=float(runtime)
        scope=metrics.get('runtime_scope','recorded final-process training/evaluation time; prior resumed allocations may be excluded')
    require(math.isfinite(runtime) and runtime>=0,'Invalid fitting runtime.')
    best=metrics.get('best_epoch_one_based')
    if best is None and metrics.get('best_epoch') is not None:
        base=metrics.get('best_epoch_index_base')
        if base is None:
            base={'zero_based':0,'one_based':1}.get(metrics.get('best_epoch_indexing'))
        require(base in (0,1),'Checkpoint epoch indexing must be explicit.')
        best=int(metrics['best_epoch'])+(1 if base==0 else 0)
    return {'system':system,'task':task or 'ALL','fold':int(fold),'seed':int(seed),
        'epochs_completed':metrics.get('epochs_completed'),'best_epoch_one_based':best,
        'optimizer_updates':metrics.get('optimizer_updates'),'trainable_parameters':metrics.get('trainable_parameters'),
        'trees_completed':metrics.get('trees_completed'),'recorded_runtime_seconds':runtime,'runtime_scope':scope,
        'peak_gpu_allocated_bytes':metrics.get('max_gpu_memory_allocated_bytes'),
        'memory_scope':metrics.get('memory_scope',metrics.get('gpu_memory_scope','recorded final-process framework-allocated peak; earlier resumed allocations may be excluded')),
        'stopping':metrics.get('stopping',metrics.get('stopping_reason','not explicitly recorded')),
        'wandb_run_url':metrics.get('wandb_run_url',metrics.get('wandb_url'))}

def load_baseline(root,source,code_root=None):
    root=Path(root); code_root=Path(code_root) if code_root else root.parent.parent/'src/classical_baselines_v1'
    marker=read_json(root/'AGGREGATION_COMPLETE.json')
    require(marker.get('status')=='PASS','Baseline upstream aggregation has not passed.')
    for filename,expected in marker['result_sha256'].items():
        require(sha(root/'results'/filename)==expected,'Baseline upstream result hash mismatch.')
    protocol=read_json(root/'protocol.json'); inputs=read_json(root/'input_manifest.json')
    training=read_json(root/'training_manifest.json'); frozen=read_json(root/'ALL_TUNING_FROZEN.json')
    require(protocol.get('target_complete')==30 and protocol.get('final_seeds')==[72,172,272],'Baseline tuning/seed protocol changed.')
    candidates=protocol['candidates']
    require(len(candidates)==30 and {c['candidate_id'] for c in candidates}==set(range(30)),'Baseline candidates incomplete.')
    require(len({object_sha({k:v for k,v in c.items() if k!='candidate_id'}) for c in candidates})==30,'Duplicate baseline configurations.')
    require(inputs['dataset_sha256']==source.dataset_sha and inputs['splits_sha256']==source.split_sha,'Baseline data/split provenance mismatch.')
    require(inputs['definition_sha256']==object_sha(protocol),'Baseline definition hash mismatch.')
    require(frozen['status']=='ALL_TUNING_FROZEN' and len(frozen['selections'])==80,'Baseline selection inventory incomplete.')
    require(frozen['protocol_sha256']==sha(root/'protocol.json') and frozen['training_manifest_sha256']==sha(root/'training_manifest.json'),'Baseline frozen inventory hash chain failed.')
    verify_sources(training,code_root)
    selected={item['study_id']:item for item in frozen['selections']}
    require(len(selected)==80,'Duplicate baseline selected studies.')
    with read_only_db(root/'studies.sqlite3') as con:
        database_definition=con.execute("SELECT value FROM metadata WHERE key='definition_sha256'").fetchone()
        require(database_definition and database_definition[0]==object_sha(protocol),'Baseline database definition changed.')
        studies=[dict(row) for row in con.execute('SELECT * FROM studies')]
        fits=[dict(row) for row in con.execute('SELECT * FROM fits')]
    require(len(studies)==80 and len(fits)==2640,'Baseline run inventory is incomplete.')
    require(all(fit['status']=='COMPLETE' for fit in fits),'Baseline fits are still pending or failed.')
    study_by_id={row['study_id']:row for row in studies}
    candidate_by_id={item['candidate_id']:item for item in candidates}
    final=[]; tuning_cost=[]; hashes={}; selection_checks=0
    for study in studies:
        sid=study['study_id']; rows=[fit for fit in fits if fit['study_id']==sid and fit['stage']=='tuning']
        require(len(rows)==30 and {row['candidate_id'] for row in rows}==set(range(30)),'Baseline study lacks 30 distinct completed candidates.')
        require(all(row['value'] is not None and math.isfinite(row['value']) for row in rows),'Baseline candidate scores invalid.')
        best=min(rows,key=lambda row:(row['value'],row['candidate_id']))
        require(study['selected_candidate']==best['candidate_id']==selected[sid]['candidate_id'],'Frozen baseline selection is not the validation minimum.')
        for fit in rows:
            directory=Path(fit['artifact_dir']); metrics=read_json(directory/'metrics.json'); config=read_json(directory/'config.json')
            require(metrics['status']=='COMPLETE' and metrics['fit_key']==fit['fit_key'],'Baseline tuning metric identity failed.')
            require(metrics['fit_config_sha256']==sha(directory/'config.json'),'Baseline tuning configuration checksum failed.')
            require(config['training_manifest_sha256']==sha(root/'training_manifest.json') and config['input_manifest_sha256']==sha(root/'input_manifest.json'),'Baseline tuning provenance failed.')
            params={k:v for k,v in candidate_by_id[fit['candidate_id']].items() if k!='candidate_id'}
            require(config['params']==params and metrics['params']==params,'Baseline tuning parameters differ from prescribed candidate.')
            require(metrics['trees_completed']==params['n_estimators'],'A baseline candidate did not grow its full tree count.')
            validate_online(metrics)
            validation=pd.read_csv(directory/'validation_predictions.csv')
            validation['task']=study['task']; validation['inchi']=source.frame.loc[validation.row_id,'inchi'].to_numpy()
            source.validate_predictions(validation,study['fold'],[study['task']],part='inner_val')
            mae=float(np.abs(validation.target-validation.prediction).mean())
            require(abs(mae-fit['value'])<1e-8 and abs(mae-metrics['validation_mae'])<1e-8,'Independently recomputed baseline validation score differs.')
            hashes[str(directory/'metrics.json')]=sha(directory/'metrics.json')
            tuning_cost.append(cost_record(metrics,'rf_'+study['representation'],study['fold'],fit['seed'],study['task']))
        selection_checks+=1
    for fit in fits:
        if fit['stage']!='final': continue
        study=study_by_id[fit['study_id']]; chosen=selected[fit['study_id']]
        require(fit['candidate_id']==chosen['candidate_id'],'Baseline final configuration differs from selection.')
        directory=Path(fit['artifact_dir']); metrics=read_json(directory/'metrics.json'); config=read_json(directory/'config.json')
        require(metrics['status']=='COMPLETE' and metrics['fit_key']==fit['fit_key'],'Baseline final metric identity failed.')
        require(config['fit_key']==fit['fit_key'] and config['stage']=='final','Baseline final configuration identity failed.')
        require(metrics['fit_config_sha256']==sha(directory/'config.json'),'Baseline final configuration checksum failed.')
        require(config['training_manifest_sha256']==sha(root/'training_manifest.json') and config['input_manifest_sha256']==sha(root/'input_manifest.json'),'Baseline final provenance failed.')
        expected_params={k:v for k,v in candidate_by_id[fit['candidate_id']].items() if k!='candidate_id'}
        require(config['params']==expected_params and metrics['params']==expected_params,'Baseline final parameters changed.')
        require(metrics['trees_completed']==expected_params['n_estimators'],'Baseline final forest is incomplete.')
        validate_online(metrics)
        model=directory/'final_model.joblib'
        require(model.is_file() and model.stat().st_size>0 and sha(model)==metrics['model_sha256'],'Baseline final model checksum failed.')
        predictions=pd.read_csv(directory/'outer_test_predictions.csv')
        for column,value in (('representation',study['representation']),('task',study['task']),('fold',study['fold']),('seed',fit['seed'])):
            require(predictions[column].eq(value).all(),f'Baseline final {column} differs from inventory.')
        source.validate_predictions(predictions,study['fold'],[study['task']])
        mae=float(np.abs(predictions.target-predictions.prediction).mean())
        require(abs(mae-metrics['outer_test_mae'])<1e-8,'Baseline final test MAE differs from saved predictions.')
        require(metrics['train_observations']==len(source.expected(study['fold'],[study['task']],'inner_train')),'Baseline final training subset changed.')
        predictions['system']='rf_'+study['representation']
        final.append(predictions[['system','task','fold','seed','row_id','inchi','target','prediction']])
        hashes[str(directory/'metrics.json')]=sha(directory/'metrics.json')
        hashes[str(directory/'outer_test_predictions.csv')]=sha(directory/'outer_test_predictions.csv')
    require(len(final)==240,'Expected 240 final baseline fits.')
    final_cost=[]
    for fit in fits:
        if fit['stage']=='final':
            study=study_by_id[fit['study_id']]
            final_cost.append(cost_record(read_json(Path(fit['artifact_dir'])/'metrics.json'),'rf_'+study['representation'],study['fold'],fit['seed'],study['task']))
    audit={'branch':'baseline','validated_tuning_fits':2400,'validated_selections':selection_checks,'validated_final_fits':240,
           'inputs':{'protocol':sha(root/'protocol.json'),'input_manifest':sha(root/'input_manifest.json'),
                     'training_manifest':sha(root/'training_manifest.json'),'frozen_inventory':sha(root/'ALL_TUNING_FROZEN.json')},
           'artifact_hashes':hashes,'source_root':str(code_root)}
    return pd.concat(final,ignore_index=True),pd.DataFrame(final_cost),pd.DataFrame(tuning_cost),audit

def checkpoint_checks(metrics,run,root):
    checked={}
    for prefix in ('best','resume'):
        value=metrics.get(prefix+'_checkpoint')
        expected=metrics.get(prefix+'_checkpoint_sha256')
        if expected is None and isinstance(metrics.get('checkpoint_sha256'),dict):
            expected=metrics['checkpoint_sha256'].get(prefix)
        require(value and expected,f'Missing {prefix} checkpoint provenance.')
        path=resolve_path(value,root)
        require(path.resolve().is_relative_to(resolve_path(run['checkpoint_dir'],root).resolve()),'Checkpoint lies outside its registered final-fit namespace.')
        require(path.is_file() and path.stat().st_size>0,f'Missing/empty {prefix} checkpoint.')
        require(sha(path)==expected,f'{prefix} checkpoint checksum failed.')
        checked[str(path)]=expected
    return checked

def load_nested(root,source,code_root=None):
    root=Path(root); manifest=read_json(root/'final_manifest.json')
    require(manifest['dataset_sha256']==source.dataset_sha and manifest['combined_split_sha256']==source.split_sha,'Nested final input provenance mismatch.')
    tuning=resolve_path(manifest['tuning_inventory'],root)
    require(sha(tuning)==manifest['tuning_inventory_sha256'],'Nested tuning inventory checksum failed.')
    inventory=read_json(tuning)
    candidate_file=resolve_path(manifest['candidate_source'],root)
    require(sha(candidate_file)==manifest['candidate_source_sha256'],'Nested candidate definition checksum failed.')
    candidate_definition=read_json(candidate_file)
    selections=inventory if isinstance(inventory,list) else inventory.get('studies',inventory.get('rows'))
    require(isinstance(selections,list) and len(selections)==90,'Expected 90 selected nested studies.')
    if isinstance(inventory,dict):
        require(not inventory.get('incomplete'),'Incomplete nested tuning inventory.')
    by_selection={}; tuning_costs=[]
    for selection in selections:
        key=(selection['backbone'].lower(),selection['mode'].lower(),int(selection['fold']),selection.get('task'))
        require(key not in by_selection,'Duplicate selected nested study.')
        counts=selection['trial_counts']
        require(selection.get('ready_to_freeze') and counts.get('COMPLETE')==10 and not any(counts.get(k,0) for k in ('RUNNING','WAITING','PRUNED')),'A nested study is not fully frozen.')
        states=selection['states_by_candidate']
        require(set(map(int,states))==set(range(10)) and all(v.count('COMPLETE')==1 and not any(s in ('RUNNING','WAITING','PRUNED') for s in v) for v in states.values()),'Nested candidate-level completion failed.')
        by_selection[key]=selection
        require(selection['candidate_file_sha256']==manifest['candidate_source_sha256'],'Nested study candidate definition changed.')
        expected_params={k:v for k,v in candidate_definition[key[0]][int(selection['best_candidate_id'])].items() if k!='candidate_id' and not (key[1]=='stl' and k=='task_weight_scheme')}
        require(expected_params==selection['best_params'],'Nested selected parameters disagree with original candidate.')
        with read_only_db(selection['database']) as con:
            trials=[dict(r) for r in con.execute('SELECT trial_id,number,state FROM trials')]
            attrs={}
            for r in con.execute('SELECT trial_id,key,value_json FROM trial_user_attributes'):
                attrs.setdefault(r['trial_id'],{})[r['key']]=json.loads(r['value_json'])
            values={r['trial_id']:r['value'] for r in con.execute('SELECT trial_id,value FROM trial_values WHERE objective=0')}
        completed=[r for r in trials if r['state']=='COMPLETE']
        require(len(completed)==10 and {int(attrs[r['trial_id']]['candidate_id']) for r in completed}==set(range(10)),'Nested SQLite candidates are not completely evaluated.')
        require(not any(r['state'] in ('RUNNING','WAITING','PRUNED') for r in trials),'Nested SQLite still contains active/pruned work.')
        require(all(math.isfinite(values[r['trial_id']]) for r in completed),'Nested candidate scores are nonfinite.')
        chosen=[r for r in completed if r['number']==selection['best_trial']]
        require(len(chosen)==1 and int(attrs[chosen[0]['trial_id']]['candidate_id'])==selection['best_candidate_id'],'Nested selected trial identity changed.')
        require(abs(values[chosen[0]['trial_id']]-min(values[r['trial_id']] for r in completed))<1e-10,'Nested selected trial is not a validation minimum.')
        for trial in trials:
            attributes=attrs.get(trial['trial_id'],{})
            tuning_costs.append({'system':key[0]+'_'+key[1],'task':key[3] or 'ALL','fold':key[2],'seed':72,
                'candidate_id':attributes.get('candidate_id'),'trial_number':trial['number'],'status':trial['state'],
                'validation_mae':values.get(trial['trial_id']),'epochs_completed':attributes.get('epochs_completed'),
                'best_epoch_zero_based':attributes.get('best_epoch'),'recorded_runtime_seconds':attributes.get('elapsed_seconds'),
                'peak_gpu_allocated_bytes':attributes.get('max_gpu_memory_allocated_bytes'),
                'runtime_scope':'recorded candidate final-process time; missing/failed attempt costs not inferred'})
    runs=manifest['runs']; require(len(runs)==270,'Expected 270 nested final fits.')
    expected_ids={(backbone,mode,task,fold,seed)
        for backbone in ('pagtn','deepgcn') for mode in ('stl','mtl')
        for task in (TASKS if mode=='stl' else (None,)) for fold in range(5) for seed in (72,172,272)}
    actual_ids={(r['backbone'],r['mode'],r.get('task'),int(r['fold']),int(r['seed'])) for r in runs}
    require(actual_ids==expected_ids and len(actual_ids)==270,'Nested final run identities changed or duplicated.')
    if manifest.get('source_files') or manifest.get('source_sha256'):
        verify_sources(manifest,code_root or manifest.get('source_root',root.parent.parent/'src/nested_final_v1'))
    final=[]; costs=[]; artifacts={}; checkpoint_hashes={}
    for run in runs:
        directory=resolve_path(run['artifact_dir'],root)
        metrics=read_json(directory/'metrics.json'); config=read_json(directory/'config.json')
        selection=by_selection[(run['backbone'],run['mode'],int(run['fold']),run.get('task'))]
        require(run['candidate_id']==selection['best_candidate_id'] and run['params']==selection['best_params'],'Final nested selection differs from the frozen study.')
        run_config=resolve_path(run['run_config'],root)
        require(sha(run_config)==run['run_config_sha256'],'Selected run configuration checksum failed.')
        require(metrics.get('status')=='COMPLETE','A nested final fit is not complete.')
        for field in ('run_key','backbone','mode','fold','seed','candidate_id'):
            require(metrics.get(field)==run[field],f'Nested metrics {field} differs from manifest.')
            require(config.get(field)==run[field],f'Nested config {field} differs from manifest.')
        require(metrics.get('protocol')==manifest['protocol'],'Mixed final protocols.')
        require(metrics.get('outer_test_used_for_selection') is False,'Outer-test exclusion metadata is missing.')
        require(metrics['tuning_inventory_sha256']==manifest['tuning_inventory_sha256'],'Nested fit tuning lineage failed.')
        if 'selected_config_sha256' in metrics:
            expected=run.get('selected_config_sha256',run.get('run_config_sha256'))
            require(expected is not None and metrics['selected_config_sha256']==expected,'Nested selected config lineage failed.')
        require(config.get('selected_params',config.get('params'))==run['params'],'Nested selected parameter values changed.')
        if 'selected_params' in metrics:
            require(metrics['selected_params']==run['params'],'Nested metric parameter values changed.')
        if 'final_manifest_sha256' in metrics:
            require(metrics['final_manifest_sha256']==sha(root/'final_manifest.json'),'Nested final manifest checksum failed.')
        config_sha=metrics.get('fit_config_sha256',metrics.get('config_file_sha256'))
        require(config_sha and config_sha==sha(directory/'config.json'),'Nested fit configuration checksum failed.')
        validate_online(metrics)
        require(metrics.get('initialization_seeded_before_model_construction') is True,'Initialization seeding provenance is missing.')
        require(50<=metrics.get('epochs_completed',0)<=200 and metrics.get('optimizer_updates',0)>0 and metrics.get('trainable_parameters',0)>0,'Incomplete nested training accounting.')
        checkpoint_hashes.update(checkpoint_checks(metrics,run,root))
        predictions=pd.read_csv(directory/'outer_test_predictions.csv').rename(columns={'y_true':'target','y_pred':'prediction'})
        tasks=TASKS if run['mode']=='mtl' else (run['task'],)
        for field,value in (('protocol',manifest['protocol']),('backbone',run['backbone']),('mode',run['mode']),('fold',run['fold']),('seed',run['seed'])):
            require(field in predictions and predictions[field].eq(value).all(),f'Nested prediction {field} identity differs.')
        require(predictions['scheme'].eq('primary').all(),'Unexpected nested partition scheme.')
        source.validate_predictions(predictions,run['fold'],tasks)
        saved_endpoint=metrics.get('outer_test_endpoint_mae')
        require(isinstance(saved_endpoint,dict) and set(saved_endpoint)==set(tasks),'Nested endpoint metric coverage differs.')
        for task,part in predictions.groupby('task'):
            mae=float(np.abs(part.target-part.prediction).mean())
            require(abs(mae-float(saved_endpoint[task]))<1e-6,'Nested saved endpoint MAE differs from predictions.')
        if metrics.get('prediction_sha256'):
            require(metrics['prediction_sha256']==sha(directory/'outer_test_predictions.csv'),'Nested prediction checksum failed.')
        predictions['system']=run['backbone']+'_'+run['mode']
        final.append(predictions[['system','task','fold','seed','row_id','inchi','target','prediction']])
        costs.append(cost_record(metrics,run['backbone']+'_'+run['mode'],run['fold'],run['seed'],run.get('task')))
        artifacts[str(directory/'metrics.json')]=sha(directory/'metrics.json')
        artifacts[str(directory/'outer_test_predictions.csv')]=sha(directory/'outer_test_predictions.csv')
    audit={'branch':'nested','validated_final_fits':270,'inputs':{'final_manifest':sha(root/'final_manifest.json'),
        'tuning_inventory':manifest['tuning_inventory_sha256']},'artifact_hashes':artifacts,'checkpoint_hashes':checkpoint_hashes}
    return pd.concat(final,ignore_index=True),pd.DataFrame(costs),pd.DataFrame(tuning_costs),audit

def summarize(raw,source):
    required=['system','task','fold','seed','row_id','inchi','target','prediction']
    require(not raw[required].isna().any().any(),'Missing raw prediction identities.')
    require(not raw.duplicated(['system','task','fold','seed','row_id']).any(),'Duplicate seed predictions.')
    groups=raw.groupby(['system','task','fold','row_id'],sort=False)
    require(groups.seed.apply(lambda values:tuple(sorted(map(int,values)))==(72,172,272)).all(),'Every prediction requires exactly three seeds.')
    require(groups.target.agg(lambda values:float(values.max()-values.min())).le(1e-6).all(),'Targets differ between seeds.')
    require(groups.inchi.nunique().eq(1).all(),'Molecular identity differs between seeds.')
    averaged=groups.agg(inchi=('inchi','first'),target=('target','first'),prediction=('prediction','mean')).reset_index()
    return summarize_averaged(averaged,source)

def summarize_averaged(averaged,source):
    averaged=averaged.copy()
    averaged['absolute_error']=(averaged.target-averaged.prediction).abs()
    for system,group in averaged.groupby('system'):
        require(len(group)==source.total_labels,f'{system}: incomplete seed-averaged OOF coverage.')
        require(set(group.task)==set(TASKS) and set(group.fold)==set(range(5)),f'{system}: incomplete endpoint/fold coverage.')
        for task,endpoint in group.groupby('task'):
            require(len(endpoint)==int(source.mask[:,TASKS.index(task)].sum()),f'{system}/{task}: endpoint count changed.')
    endpoint_fold=averaged.groupby(['system','task','fold']).agg(mae=('absolute_error','mean'),observations=('row_id','size')).reset_index()
    endpoint=endpoint_fold.groupby(['system','task']).agg(mae_mean=('mae','mean'),mae_sd=('mae','std'),folds=('fold','size'),observations=('observations','sum')).reset_index()
    require(endpoint.folds.eq(5).all(),'Every endpoint requires five fold metrics.')
    macro=[]
    for (system,fold),group in endpoint_fold.groupby(['system','fold']):
        require(set(group.task)==set(TASKS),'Incomplete eight-endpoint macro fold.')
        six=group[~group.task.isin(['MP-KV','MP-VAN'])]
        macro.append({'system':system,'fold':fold,'macro_mae':float(group.mae.mean()),'six_macro_mae':float(six.mae.mean())})
    macro=pd.DataFrame(macro); overall=[]
    for system,group in macro.groupby('system'):
        observed=averaged[averaged.system==system]
        overall.append({'system':system,'macro_mean':float(group.macro_mae.mean()),'macro_sd':float(group.macro_mae.std(ddof=1)),
            'six_macro_mean':float(group.six_macro_mae.mean()),'six_macro_sd':float(group.six_macro_mae.std(ddof=1)),
            'micro_mae':float(observed.absolute_error.mean()),'observations':len(observed)})
    return averaged,endpoint_fold,endpoint,macro,pd.DataFrame(overall)

def paired_bootstrap(averaged,source,samples=10000,seed=72):
    require(samples>0,'Bootstrap sample count must be positive.')
    pairs=[]; endpoints=[]; matrices=[]; presence=[]
    for backbone in ('pagtn','deepgcn'):
        stl=averaged[averaged.system==backbone+'_stl']
        mtl=averaged[averaged.system==backbone+'_mtl']
        require(len(stl)==source.total_labels and len(mtl)==source.total_labels,'STL/MTL systems incomplete for paired comparison.')
        keys=['task','fold','row_id','inchi']
        paired=stl[keys+['target','prediction','absolute_error']].merge(
            mtl[keys+['target','prediction','absolute_error']],on=keys,how='outer',validate='one_to_one',indicator=True,suffixes=('_stl','_mtl'))
        require(paired['_merge'].eq('both').all(),'STL/MTL predictions are not exactly paired.')
        require(np.allclose(paired.target_stl,paired.target_mtl,rtol=0,atol=1e-6),'Paired STL/MTL targets differ.')
        paired['backbone']=backbone
        paired['delta_contribution']=paired.absolute_error_stl-paired.absolute_error_mtl
        pairs.append(paired.drop(columns='_merge'))
        for task in TASKS:
            rows=paired[paired.task==task]
            delta=np.zeros(len(source.frame),dtype=np.float64)
            mask=np.zeros(len(source.frame),dtype=np.float64)
            delta[rows.row_id.to_numpy()]=rows.delta_contribution.to_numpy()
            mask[rows.row_id.to_numpy()]=1
            matrices.append(delta); presence.append(mask)
            endpoints.append({'backbone':backbone,'task':task,'observations':len(rows),
                'pooled_stl_mae':float(rows.absolute_error_stl.mean()),'pooled_mtl_mae':float(rows.absolute_error_mtl.mean()),
                'pooled_delta_mae':float(rows.delta_contribution.mean())})
    contributions=np.stack(matrices,axis=1); masks=np.stack(presence,axis=1)
    estimates=np.empty((samples,len(endpoints)),dtype=np.float64)
    rng=np.random.default_rng(seed); n=len(source.frame)
    # The same molecule resampling weights are used for all endpoints and both
    # backbones. This retains dependencies between labels on the same molecule.
    for start in range(0,samples,32):
        count=min(32,samples-start)
        draws=rng.integers(0,n,size=(count,n),dtype=np.int32)
        weights=np.stack([np.bincount(row,minlength=n) for row in draws]).astype(np.float64)
        denominators=weights@masks
        require((denominators>0).all(),'A bootstrap sample lacks an endpoint; increase labels or use a documented alternative.')
        estimates[start:start+count]=(weights@contributions)/denominators
    for column,row in enumerate(endpoints):
        row.update(ci_low=float(np.quantile(estimates[:,column],.025)),ci_high=float(np.quantile(estimates[:,column],.975)),
            bootstrap_samples=samples,bootstrap_seed=seed,
            estimand='pooled endpoint MAE(STL)-MAE(MTL), conditional on fitted seed-averaged models',
            resampling='unstratified molecule bootstrap across pooled outer folds; shared weights for all endpoints/backbones')
    return pd.concat(pairs,ignore_index=True),pd.DataFrame(endpoints)

def summarize_costs(costs):
    costs=costs.copy()
    numeric=['epochs_completed','best_epoch_one_based','optimizer_updates','trainable_parameters','trees_completed','recorded_runtime_seconds','peak_gpu_allocated_bytes']
    for column in numeric: costs[column]=pd.to_numeric(costs[column],errors='coerce')
    records=[]
    for system,group in costs.groupby('system'):
        per_seed=group.groupby(['fold','seed'])[['recorded_runtime_seconds','optimizer_updates','trainable_parameters']].sum(min_count=1)
        per_fold=group.groupby('fold')[['recorded_runtime_seconds','optimizer_updates','trainable_parameters']].sum(min_count=1)
        records.append({'system':system,'final_fits':len(group),'folds':group.fold.nunique(),'seeds':group.seed.nunique(),
            'mean_completed_epochs_per_fit':group.epochs_completed.mean(),'mean_selected_checkpoint_epoch_one_based':group.best_epoch_one_based.mean(),
            'fits_reaching_200_epochs':int(group.epochs_completed.eq(200).sum()) if group.epochs_completed.notna().all() else np.nan,
            'mean_trees_per_fit':group.trees_completed.mean(),
            'mean_updates_per_single_seed_eight_endpoint_system':per_seed.optimizer_updates.mean(),
            'mean_updates_per_three_seed_eight_endpoint_system':per_fold.optimizer_updates.mean(),
            'mean_recorded_hours_per_single_seed_eight_endpoint_system':per_seed.recorded_runtime_seconds.mean()/3600,
            'mean_recorded_hours_per_three_seed_eight_endpoint_system':per_fold.recorded_runtime_seconds.mean()/3600,
            'mean_parameters_per_single_seed_eight_endpoint_system':per_seed.trainable_parameters.mean(),
            'mean_parameters_per_three_seed_eight_endpoint_system':per_fold.trainable_parameters.mean(),
            'maximum_recorded_single_fit_gpu_allocated_MiB':group.peak_gpu_allocated_bytes.max()/2**20,
            'recorded_runtime_scope':' | '.join(sorted(set(group.runtime_scope))),
            'memory_scope':' | '.join(sorted(set(group.memory_scope)))})
    return costs,pd.DataFrame(records)

def display_frame(frame):
    result=frame.copy()
    if 'task' in result:
        result['endpoint']=result.task.map(dict(zip(TASKS,('NP-K','SNP-K','MP-K','P-K','NP-VDK','SNP-VDK','MP-VDK','P-VDK'))))
        result['_task_rank']=result.task.map({task:i for i,task in enumerate(TASKS)})
    if 'system' in result:
        result['_system_rank']=result.system.map({system:i for i,system in enumerate(SYSTEM_ORDER)})
        result['model']=result.system.map(SYSTEM_LABEL)
    sort=[key for key in ('_system_rank','_task_rank','fold','seed') if key in result]
    if sort: result=result.sort_values(sort)
    return result.drop(columns=[key for key in ('_system_rank','_task_rank') if key in result])

def fmt(mean,sd=None):
    return f'{mean:.2f}' if sd is None else f'${mean:.2f}\\pm{sd:.2f}$'

def tex_table(caption,label,headers,rows,note):
    spec='l'+'r'*(len(headers)-1)
    return ('\\begin{table*}[!t]\n\\caption{'+caption+'}\n\\label{'+label+'}\n\\centering\n\\scriptsize\n'
        '\\begin{tabular}{@{}'+spec+'@{}}\n\\toprule\n'+' & '.join(headers)+' \\\\\n\\midrule\n'
        +'\n'.join(' & '.join(map(str,row))+' \\\\' for row in rows)
        +'\n\\bottomrule\n\\end{tabular}\n\\parbox{0.98\\textwidth}{\\scriptsize '+note+'}\n\\end{table*}\n')

def export_tables(output,endpoint,overall,comparison=None,costs=None):
    systems=[s for s in SYSTEM_ORDER if s in set(endpoint.system)]
    indexed=endpoint.set_index(['system','task']); overall_indexed=overall.set_index('system')
    rows=[]
    for task in TASKS:
        name=display_frame(pd.DataFrame({'task':[task]})).endpoint.iloc[0]
        rows.append([name]+[fmt(indexed.loc[(s,task),'mae_mean'],indexed.loc[(s,task),'mae_sd']) for s in systems])
    rows.append(['Eight-endpoint macro']+[fmt(overall_indexed.loc[s,'macro_mean'],overall_indexed.loc[s,'macro_sd']) for s in systems])
    rows.append(['Six-endpoint macro']+[fmt(overall_indexed.loc[s,'six_macro_mean'],overall_indexed.loc[s,'six_macro_sd']) for s in systems])
    rows.append(['Pooled micro']+[fmt(overall_indexed.loc[s,'micro_mae']) for s in systems])
    caption='Predictive performance after independent inner-validation configuration selection and three-seed prediction averaging.'
    note='Endpoint and macro values are mean $\\pm$ sample SD across five outer folds. Six-endpoint macro excludes MP-K and MP-VDK. Micro-MAE pools observed compound--endpoint errors. Values are RI units. Baselines use 30 candidates per study and graph models use 10.'
    (output/'model_comparison_table.tex').write_text(tex_table(caption,'tbl:nested_model_comparison',['Endpoint']+[SYSTEM_LABEL[s] for s in systems],rows,note),encoding='utf-8')
    if all(s in systems for s in ('pagtn_stl','pagtn_mtl','deepgcn_stl','deepgcn_mtl')):
        main=[]
        for task in TASKS:
            name=display_frame(pd.DataFrame({'task':[task]})).endpoint.iloc[0]; row=[name,str(int(indexed.loc[('pagtn_stl',task),'observations']))]
            for backbone in ('pagtn','deepgcn'):
                stl=indexed.loc[(backbone+'_stl',task)]; mtl=indexed.loc[(backbone+'_mtl',task)]
                row.extend([fmt(stl.mae_mean,stl.mae_sd),fmt(mtl.mae_mean,mtl.mae_sd),f'{100*(stl.mae_mean-mtl.mae_mean)/stl.mae_mean:+.1f}'])
            main.append(row)
        (output/'main_performance_table.tex').write_text(tex_table(
            'Within-backbone STL and MTL performance after nested configuration selection.', 'tbl:performance_nested',
            ['Endpoint','$n$','PAGTN STL','PAGTN MTL','Gain (\\%)','DeepGCN--RT STL','DeepGCN--RT MTL','Gain (\\%)'],main,
            'MAEs are outer-fold mean $\\pm$ sample SD after averaging predictions across seeds 72, 172 and 272. Gain is calculated from the displayed fold-mean estimand: $100(\\mathrm{MAE}_{STL}-\\mathrm{MAE}_{MTL})/\\mathrm{MAE}_{STL}$. Positive values favor MTL.'),encoding='utf-8')
    if comparison is not None:
        rows=[]
        for _,row in comparison.iterrows():
            endpoint=display_frame(pd.DataFrame({'task':[row.task]})).endpoint.iloc[0]
            rows.append([row.backbone,endpoint,str(int(row.observations)),f'{row.pooled_delta_mae:.2f}',f'[{row.ci_low:.2f}, {row.ci_high:.2f}]'])
        (output/'paired_difference_intervals.tex').write_text(tex_table(
            'Paired pooled-endpoint STL-minus-MTL MAE differences and molecule-bootstrap intervals.',
            'tbl:nested_paired_intervals',['Backbone','Endpoint','$n$','$\\Delta$MAE','95\\% CI'],rows,
            'These pooled-endpoint estimands differ from the unweighted fold means in the main performance table. Shared molecule resampling weights are used for both models, both backbones and all endpoints. Intervals are unadjusted and conditional on the fitted, seed-averaged models; they do not capture repeated-refitting variability.'),encoding='utf-8')
    if costs is not None:
        rows=[]
        for _,row in costs.iterrows():
            epochs='N/A' if pd.isna(row.mean_completed_epochs_per_fit) else f'{row.mean_completed_epochs_per_fit:.1f}'
            updates='N/A' if pd.isna(row.mean_updates_per_three_seed_eight_endpoint_system) else f'{row.mean_updates_per_three_seed_eight_endpoint_system:,.0f}'
            rows.append([SYSTEM_LABEL[row.system],str(int(row.final_fits)),epochs,updates,f'{row.mean_recorded_hours_per_three_seed_eight_endpoint_system:.3f}'])
        (output/'training_accounting_table.tex').write_text(tex_table(
            'Recorded final-fitting effort for the complete three-seed eight-endpoint prediction system.',
            'tbl:nested_training_accounting',['Model','Fits','Epochs/fit','Updates/system/fold','Recorded h/system/fold'],rows,
            'A complete system contains eight STL models or one MTL model per seed, with three final seeds. Epochs refer to individual fits; updates and runtime sum the complete three-seed system within each fold before averaging. Forests have fixed tree counts and no gradient-update or epoch interpretation. Runtime scopes are given in the machine-readable accounting table and must not be relabelled total allocation costs.'),encoding='utf-8')

def draft_text(branch,overall,output,comparison=None):
    lines=['Evaluation summary','']
    for _,row in overall.iterrows():
        lines.append(f'{SYSTEM_LABEL[row.system]}: eight-endpoint macro-MAE {row.macro_mean:.2f} ± {row.macro_sd:.2f}; six-endpoint macro-MAE {row.six_macro_mean:.2f} ± {row.six_macro_sd:.2f}; pooled micro-MAE {row.micro_mae:.2f} RI units.')
    lines.extend(['','Endpoint and macro values are means ± sample SD across five outer folds. Each molecule–endpoint prediction was averaged across seeds 72, 172 and 272 before scoring. All quantities use observed labels only.'])
    if branch in ('nested','combined'):
        index=overall.set_index('system')
        for backbone in ('pagtn','deepgcn'):
            stl=index.loc[backbone+'_stl']; mtl=index.loc[backbone+'_mtl']
            gain=100*(stl.macro_mean-mtl.macro_mean)/stl.macro_mean
            lines.append(f'{backbone}: MTL eight-endpoint macro change {stl.macro_mean:.2f} → {mtl.macro_mean:.2f} RI units ({gain:+.1f}% relative improvement; negative indicates higher MTL error).')
        lines.extend(['','Configuration selection, early stopping, and checkpoint selection used the inner partitions of each outer fold. The structural comparison used fixed configurations.'])
    if branch in ('baseline','combined'):
        lines.extend(['','The endpoint-specific random forests used Morgan fingerprints or RDKit 2D descriptors and used the same molecular partitions and observed labels as the graph models. Each baseline study used 30 prespecified candidates with inner-validation MAE selection, compared with 10 graph candidates. Descriptor imputation was fitted using inner-training observations only. Selected models were fitted with three seeds and their predictions averaged before outer-test evaluation. The verified tables provide endpoint, macro and pooled-micro results.'])
    lines.extend(['','Training costs cover eight STL models or one MTL model per seed. Recorded runtime and allocated GPU time are reported separately. Empty fields indicate unavailable measurements.'])
    (output/'manuscript_response_insertions.txt').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')

def export_resource(final_root,source,output):
    root=Path(final_root); manifest=read_json(root/'final_manifest.json'); chunks=[]
    for run in manifest['runs']:
        if run['backbone']!='pagtn' or run['mode']!='mtl': continue
        directory=resolve_path(run['artifact_dir'],root); metrics=read_json(directory/'metrics.json')
        path=directory/'outer_test_all_outputs.csv'
        expected_sha=metrics.get('all_outputs_prediction_sha256',metrics.get('all_outputs_sha256'))
        require(expected_sha and path.is_file() and sha(path)==expected_sha,'PAGTN all-endpoint resource sidecar checksum failed.')
        frame=pd.read_csv(path).rename(columns={'y_true':'target','y_pred':'prediction'})
        require({'task','row_id','inchi','target','prediction','observed','seed','fold'}<=set(frame),'All-output resource columns missing.')
        require(not frame.duplicated(['task','row_id']).any(),'Duplicate all-output resource pairs.')
        require(frame.seed.eq(run['seed']).all() and frame.fold.eq(run['fold']).all(),'Resource seed/fold identity changed.')
        expected_rows=set(source.split['folds'][run['fold']]['outer_test_row_ids'])
        require(set(frame.task)==set(TASKS) and len(frame)==len(expected_rows)*8,'All-output resource endpoint coverage changed.')
        require(np.isfinite(frame.prediction).all(),'Nonfinite all-output predictions.')
        require(frame.inchi.eq(source.frame.loc[frame.row_id,'inchi'].to_numpy()).all(),'All-output molecular identities changed.')
        for task,part in frame.groupby('task'):
            require(set(part.row_id)==expected_rows,'All-output molecules differ from outer-test assignments.')
            j=TASKS.index(task); observed=source.mask[part.row_id.to_numpy(),j]
            require(np.array_equal(part.observed.to_numpy(dtype=bool),observed),'All-output availability mask changed.')
            require(np.allclose(part.target.to_numpy()[observed],source.y[part.row_id.to_numpy()[observed],j],rtol=0,atol=1e-6),'All-output observed targets changed.')
            require(part.target.isna().to_numpy()[~observed].all(),'Unobserved all-output targets must remain missing.')
        rows=np.asarray(source.split['folds'][run['fold']]['outer_test_row_ids'],dtype=np.int64)
        expected=[]
        for j,task in enumerate(TASKS):
            expected.append(pd.DataFrame({'task':task,'row_id':rows,'source_inchi':source.frame.loc[rows,'inchi'].to_numpy(),
                'source_observed':source.mask[rows,j],'source_target':source.y[rows,j]}))
        expected=pd.concat(expected,ignore_index=True)
        joined=expected.merge(frame,on=['task','row_id'],how='outer',validate='one_to_one',indicator=True)
        require(joined['_merge'].eq('both').all(),'Resource lacks some unobserved compound--endpoint pairs.')
        require(joined.source_inchi.eq(joined.inchi).all(),'Resource molecular identities changed.')
        require(joined.observed.isin([0,1,False,True]).all() and joined.observed.astype(bool).eq(joined.source_observed).all(),'Resource availability mask changed.')
        observed=joined.source_observed.to_numpy()
        require(np.allclose(joined.loc[observed,'target'],joined.loc[observed,'source_target'],rtol=0,atol=1e-6),'Resource observed targets changed.')
        require(joined.loc[~observed,'target'].isna().all(),'Unobserved resource values must not be presented as experimental targets.')
        require(np.isfinite(joined.prediction).all(),'Resource predictions are nonfinite.')
        chunks.append(frame[['task','row_id','inchi','fold','seed','observed','target','prediction']])
    require(len(chunks)==15,'Expected 15 PAGTN MTL resource sidecars.')
    raw=pd.concat(chunks,ignore_index=True)
    groups=raw.groupby(['task','row_id','fold'],sort=False)
    require(groups.seed.apply(lambda values:tuple(sorted(map(int,values)))==(72,172,272)).all(),'Resource seed coverage incomplete.')
    averaged=groups.agg(inchi=('inchi','first'),observed=('observed','first'),experimental_RI=('target','first'),predicted_RI=('prediction','mean')).reset_index()
    require(len(averaged)==len(source.frame)*8,'Resource must include all eight endpoints for every molecule.')
    require(int(averaged.observed.sum())==source.total_labels,'Resource observed-label count changed.')
    averaged['smiles']=source.frame.loc[averaged.row_id,'smiles'].to_numpy()
    averaged=display_frame(averaged)
    averaged.to_csv(output/'primary_pagtn_all_endpoint_predictions_long.csv',index=False)
    wide=source.frame[['inchi','smiles']].copy(); wide.index.name='row_id'
    for task in TASKS:
        endpoint=display_frame(pd.DataFrame({'task':[task]})).endpoint.iloc[0]
        subset=averaged[averaged.task==task].set_index('row_id')
        require(set(subset.index)==set(wide.index),'Resource wide-matrix identities incomplete.')
        for col,suffix in (('predicted_RI','predicted'),('experimental_RI','experimental'),('observed','observed')):
            wide[endpoint+'_'+suffix]=subset[col]
    wide.to_csv(output/'primary_pagtn_all_endpoint_predictions.csv')
    summary={'molecules':len(source.frame),'predicted_compound_endpoint_pairs':len(averaged),
        'observed_experimental_pairs':source.total_labels,
        'predicted_pairs_without_curated_experimental_values':len(averaged)-source.total_labels,
        'method':'Fold-specific PAGTN MTL; three seed predictions averaged; every molecule assigned only to its outer-test models',
        'interpretation':'Predicted values are not new experimental observations or calibrated uncertainty estimates.'}
    (output/'prediction_resource_summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    return summary

def figures(output,endpoint,overall,comparison):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return {'status':'NOT_GENERATED','reason':'matplotlib unavailable; numeric outputs remain complete'}
    generated=[]
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'):
            path=output/(name+'.'+ext); fig.savefig(path,dpi=300,bbox_inches='tight'); generated.append(path.name)
        plt.close(fig)
    graph_systems={'pagtn_stl','pagtn_mtl','deepgcn_stl','deepgcn_mtl'}
    labels=['NP-K','SNP-K','MP-K','P-K','NP-VDK','SNP-VDK','MP-VDK','P-VDK']
    if graph_systems<=set(endpoint.system):
        fig,axes=plt.subplots(1,2,figsize=(13,5))
        for axis,backbone in zip(axes,('pagtn','deepgcn')):
            for offset,mode,color in ((-.18,'stl','#536878'),(.18,'mtl','#007A87')):
                values=endpoint[endpoint.system.eq(backbone+'_'+mode)].set_index('task').loc[list(TASKS)]
                axis.bar(np.arange(8)+offset,values.mae_mean,.36,yerr=values.mae_sd,color=color,label=mode.upper(),capsize=2)
            axis.set_xticks(np.arange(8),labels,rotation=45,ha='right'); axis.set_ylabel('Outer-fold MAE (RI units)')
            axis.set_title('PAGTN' if backbone=='pagtn' else 'DeepGCN–RT'); axis.legend(frameon=False)
        save(fig,'nested_endpoint_performance')
    if comparison is not None:
        fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
        for axis,backbone in zip(axes,('pagtn','deepgcn')):
            rows=comparison[comparison.backbone.eq(backbone)].set_index('task').loc[list(TASKS)]
            axis.hlines(np.arange(8),rows.ci_low,rows.ci_high,color='#007A87')
            axis.plot(rows.pooled_delta_mae,np.arange(8),'o',color='#007A87')
            axis.axvline(0,color='#666666',lw=.8); axis.set_yticks(np.arange(8),labels)
            axis.set_xlabel('Pooled ΔMAE: STL − MTL (RI units)'); axis.set_title(backbone)
        axes[0].invert_yaxis(); save(fig,'nested_transfer_intervals')
    ordered=overall.set_index('system').loc[[s for s in SYSTEM_ORDER if s in set(overall.system)]]
    fig,axis=plt.subplots(figsize=(8,4))
    axis.barh(np.arange(len(ordered)),ordered.macro_mean,xerr=ordered.macro_sd,color='#536878',capsize=3)
    axis.set_yticks(np.arange(len(ordered)),[SYSTEM_LABEL[s].replace('--','–') for s in ordered.index]); axis.invert_yaxis()
    axis.set_xlabel('Eight-endpoint outer-fold macro-MAE (RI units)'); save(fig,'model_macro_comparison')
    return {'status':'PASS','matplotlib_version':matplotlib.__version__,'files':generated,
            'error_bars':'Endpoint/macro plots: sample SD across five folds; transfer plot: unadjusted pooled-endpoint 95% molecule-bootstrap CIs'}

def report_valid(path):
    path=Path(path); marker=read_json(path/'REPORT_COMPLETE.json')
    require(marker.get('status')=='PASS' and marker.get('schema')==SCHEMA,'Report completion marker is invalid.')
    for name,expected in marker['artifact_sha256'].items():
        require((path/name).is_file() and sha(path/name)==expected,f'Report output checksum failed: {name}')
    require(sha(marker['dataset'])==marker['dataset_sha256'] and sha(marker['splits'])==marker['split_sha256'],'Completed report input data changed.')
    return marker

def write_report(branch,output,source,artifacts,costs,tuning_cost,audit,comparison=None,resource=None):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    averaged,endpoint_fold,endpoint,macro,overall=artifacts
    for name,frame in (('seed_averaged_oof_predictions.csv',averaged),('endpoint_fold_metrics.csv',endpoint_fold),
        ('endpoint_summary.csv',endpoint),('macro_fold_metrics.csv',macro),('overall_summary.csv',overall)):
        display_frame(frame).to_csv(output/name,index=False)
    cost_summary=None
    if costs is not None:
        normalized,cost_summary=summarize_costs(costs)
        display_frame(normalized).to_csv(output/'final_fit_accounting.csv',index=False)
        display_frame(cost_summary).to_csv(output/'training_accounting_summary.csv',index=False)
    if tuning_cost is not None:
        display_frame(tuning_cost).to_csv(output/'tuning_fit_accounting.csv',index=False)
    if comparison is not None:
        display_frame(comparison).to_csv(output/'stl_mtl_pooled_difference_intervals.csv',index=False)
    export_tables(output,endpoint,overall,comparison,cost_summary)
    draft_text(branch,overall,output,comparison)
    figure_status=figures(output,endpoint,overall,comparison)
    (output/'figure_manifest.json').write_text(json.dumps(figure_status,indent=2)+'\n',encoding='utf-8')
    notes=(
        'All statistics were independently recomputed from prediction records after complete frozen selection.\n'
        'Endpoint/macro estimates: unweighted mean and sample SD of five outer-fold MAEs.\n'
        'Seed averaging: average each molecule-endpoint prediction across seeds 72, 172, and 272 before scoring.\n'
        'Six-endpoint macro excludes MP-K and MP-VDK. Micro pools observed compound-endpoint errors.\n'
        'Bootstrap intervals: pooled endpoint STL-minus-MTL MAE; joint molecule resampling, shared across endpoints/backbones; conditional on fitted models, unadjusted.\n'
        'Fold-mean gains and pooled CI point estimates are distinct estimands and are labelled separately.\n'
        'Costs compare complete eight-STL vs one-MTL systems and distinguish single-seed from three-seed ensembles.\n'
        'Runtime and memory retain their recorded scopes; missing costs are not zero. Tuning cost and final-fitting cost are separate.\n'
        'Candidate counts: 30 per random-forest study and 10 per graph-model study.\n')
    (output/'READ_ME.txt').write_text(notes,encoding='utf-8')
    audit.update({'schema':SCHEMA,'status':'PASS','branch':branch,'completed_at_utc':now(),
        'dataset':str(source.dataset_path),'dataset_sha256':source.dataset_sha,
        'split_sha256':sha(source.split_path) if hasattr(source,'split_path') else None,
        'source_molecules':len(source.frame),'source_observed_labels':source.total_labels,
        'systems':sorted(set(averaged.system)),'averaged_prediction_rows':len(averaged),
        'reporter_source_sha256':sha(Path(__file__)),'figure_status':figure_status,
        'resource':resource,'validation_scope':'Source, selection, configuration, prediction, checkpoint, and run metadata'})
    (output/'validation_audit.json').write_text(json.dumps(audit,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    files=[p for p in output.iterdir() if p.is_file() and p.name not in ('REPORT_COMPLETE.json','REPORT_FAILURE.json','report.lock')]
    marker={'schema':SCHEMA,'status':'PASS','branch':branch,'completed_at_utc':now(),
        'dataset_sha256':source.dataset_sha,'split_sha256':source.split_sha,
        'dataset':str(source.dataset_path),'splits':str(source.split_path),
        'systems':sorted(set(averaged.system)),'artifact_sha256':{p.name:sha(p) for p in files}}
    (output/'REPORT_COMPLETE.json').write_text(json.dumps(marker,indent=2)+'\n',encoding='utf-8')
    return marker

def ready(branch,root):
    root=Path(root)
    if branch=='baseline':
        marker=root/'AGGREGATION_COMPLETE.json'
        return marker.is_file() and read_json(marker).get('status')=='PASS'
    manifest=root/'final_manifest.json'
    if not manifest.is_file(): return False
    runs=read_json(manifest).get('runs',[])
    return len(runs)==270 and all((resolve_path(run['artifact_dir'],root)/'metrics.json').is_file()
        and read_json(resolve_path(run['artifact_dir'],root)/'metrics.json').get('status')=='COMPLETE' for run in runs)

def execute(args):
    output=args.output.resolve()
    with report_lock(output):
        if (output/'REPORT_COMPLETE.json').exists():
            marker=report_valid(output); print(json.dumps({'status':'ALREADY_COMPLETE','report':str(output),'branch':marker['branch']})); return
        if args.command=='combined':
            baseline=report_valid(args.baseline_report); nested=report_valid(args.nested_report)
            require(baseline['dataset_sha256']==nested['dataset_sha256'] and baseline['split_sha256']==nested['split_sha256'],'Cannot combine different data/split protocols.')
            source=Source(Path(nested['dataset']),Path(nested['splits']))
            averaged=pd.concat([pd.read_csv(args.baseline_report/'seed_averaged_oof_predictions.csv'),pd.read_csv(args.nested_report/'seed_averaged_oof_predictions.csv')],ignore_index=True)
            require(set(averaged.system)==set(SYSTEM_ORDER),'Combined report requires all six systems.')
            for (system,fold),frame in averaged.groupby(['system','fold']): source.validate_predictions(frame,fold,TASKS)
            artifacts=summarize_averaged(averaged,source)
            costs=pd.concat([pd.read_csv(args.baseline_report/'final_fit_accounting.csv'),pd.read_csv(args.nested_report/'final_fit_accounting.csv')],ignore_index=True)
            comparison=pd.read_csv(args.nested_report/'stl_mtl_pooled_difference_intervals.csv')
            audit={'parent_reports':{'baseline':sha(args.baseline_report/'REPORT_COMPLETE.json'),'nested':sha(args.nested_report/'REPORT_COMPLETE.json')}}
            write_report('combined',output,source,artifacts,costs,None,audit,comparison)
        else:
            source=Source(args.dataset,args.splits)
            root=args.baseline_root if args.command=='baseline' else args.final_root
            require(ready(args.command,root),'Experiment is not complete; report not generated.')
            raw,costs,tuning,audit=(load_baseline(root,source,args.code_root) if args.command=='baseline' else load_nested(root,source,args.code_root))
            artifacts=summarize(raw,source); comparison=None; resource=None
            if args.command=='nested':
                pairs,comparison=paired_bootstrap(artifacts[0],source,args.bootstrap_samples,args.bootstrap_seed)
                pairs.to_csv(output/'paired_seed_averaged_predictions.csv',index=False)
                resource=export_resource(root,source,output)
            write_report(args.command,output,source,artifacts,costs,tuning,audit,comparison,resource)
        print(json.dumps({'status':'PASS','report':str(output),'branch':args.command},indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('ready'); p.add_argument('--branch',choices=('baseline','nested'),required=True); p.add_argument('--root',type=Path,required=True)
    for command in ('baseline','nested'):
        p=sub.add_parser(command); p.add_argument('--dataset',type=Path,required=True); p.add_argument('--splits',type=Path,required=True)
        p.add_argument('--output',type=Path,required=True); p.add_argument('--code-root',type=Path)
        if command=='baseline': p.add_argument('--baseline-root',type=Path,required=True)
        else:
            p.add_argument('--final-root',type=Path,required=True); p.add_argument('--bootstrap-samples',type=int,default=10000); p.add_argument('--bootstrap-seed',type=int,default=72)
    p=sub.add_parser('combined'); p.add_argument('--baseline-report',type=Path,required=True); p.add_argument('--nested-report',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='ready':
        result=ready(args.branch,args.root); print(json.dumps({'ready':result,'branch':args.branch,'root':str(args.root)})); return 0 if result else 3
    try: execute(args)
    except Exception as exc:
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/'REPORT_FAILURE.json').write_text(json.dumps({'status':'FAIL','at_utc':now(),'type':type(exc).__name__,'error':str(exc)},indent=2)+'\n',encoding='utf-8')
        raise
    return 0

if __name__=='__main__': raise SystemExit(main())
