#!/usr/bin/env python
"""One frozen source-holdout fit, with online tracking and identity-checked RNG recovery."""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import time
from protocol import TAG,TASKS,PARAMS,TRAINING,sha256,atomic_json,validate_manifest,write_csv

def make_model(mode,seed):
    from pytorch_lightning import seed_everything
    from vendor.mtl_model import PAGTNLightning
    from vendor.stl_model import PAGTNSingleTaskLightning
    seed_everything(seed,workers=True)
    common={k:v for k,v in PARAMS.items() if k!='candidate_id'}
    common['output_node_features']=PARAMS['hidden_features']
    if mode=='mtl':return PAGTNLightning(n_tasks=8,task_weights=[1.]*8,log_train_task_metrics=False,**common)
    return PAGTNSingleTaskLightning(**common)

def prediction_rows(batches,run,rows,expected,partition):
    tasks=TASKS if run['mode']=='mtl' else (run['task'],)
    result=[]
    for b in batches:
        pred=b['y_pred'].detach().cpu().reshape(-1,len(tasks)).tolist()
        for j,rid in enumerate(b['row_id']):
            rid=int(rid);r=rows[rid]
            if str(b['inchi'][j])!=r['inchi']:raise RuntimeError('Prediction identity mismatch')
            for k,t in enumerate(tasks):
                if not int(r[t]):continue
                y=float(r[t+'_value']);p=float(pred[j][k])
                if not math.isfinite(y) or not math.isfinite(p):raise RuntimeError('Nonfinite prediction')
                result.append({'protocol':TAG,'holdout':run['holdout'],'mode':run['mode'],'seed':run['seed'],
                    'partition':partition,'row_id':rid,'inchi':r['inchi'],'smiles':r['smiles'],'task':t,
                    'y_true':y,'y_pred':p,'absolute_error':abs(y-p)})
    identities=[(r['row_id'],r['task']) for r in result]
    want={(i,t) for i in expected for t in tasks if int(rows[i][t])}
    if len(identities)!=len(set(identities)) or set(identities)!=want:raise RuntimeError('Missing or duplicate prediction identities')
    return result

def execute(a):
    import torch
    import wandb
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import Callback,EarlyStopping,LearningRateMonitor,ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger,WandbLogger
    from vendor.lightning_state import EpochRNGState,EpochTimeGuard
    from data_adapter import make_loaders
    from status import check_run
    m=validate_manifest(a.manifest);run=m['runs'][a.run_index]
    if run['run_index']!=a.run_index:raise RuntimeError('Run index mismatch')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU or alternate-model fallback is allowed')
    base=a.output_root.resolve()/('smoke' if a.smoke else 'real')
    out=base/'runs'/run['run_key'];ckpt=base/'checkpoints'/run['run_key']
    state=check_run(a.manifest,a.output_root,run,a.smoke)
    if state['status']=='COMPLETE':print(json.dumps(state));return 0
    if state['status']=='INVALID':raise RuntimeError(str(state))
    out.mkdir(parents=True,exist_ok=True);ckpt.mkdir(parents=True,exist_ok=True)
    identity={'manifest_sha256':sha256(a.manifest),'run':run,'smoke':a.smoke,'source_files':m['source_files']}
    identity_path=out/'resume_identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text())!=identity:raise RuntimeError('Resume identity changed')
    atomic_json(identity_path,identity)
    loaders,train_generator,rows=make_loaders(a.manifest.parent,m['holdouts'][run['holdout']],run,
                                            a.featurized_dir,a.num_workers,a.smoke)
    if a.deadline_unix is not None and a.deadline_unix-time.time()<600:
        atomic_json(out/'NOT_STARTED.json',{'identity':identity,'reason':'insufficient shared allocation time after cache setup','training_started':False})
        return 76
    max_epochs,min_epochs,patience=(1,1,1) if a.smoke else (200,50,30)
    monitor='val_mae_avg' if run['mode']=='mtl' else 'val_mae'
    run_id=run['run_key']+('_DISPOSABLE_SMOKE' if a.smoke else '')
    (base/'wandb').mkdir(parents=True,exist_ok=True)
    wb=wandb.init(project='GCRI-Source-Holdout-V1-Smoke' if a.smoke else 'GCRI-Source-Holdout-V1',
        entity=a.wandb_entity,name=run_id,id=run_id,resume='allow',mode='online',
        group=TAG+('-DISPOSABLE-SMOKE' if a.smoke else '-12FITS'),job_type='validation-only-smoke' if a.smoke else 'source-purged-fixed-refit',
        dir=str(base/'wandb'),settings=wandb.Settings(init_timeout=300),
        config={'protocol':TAG,**run,'params':PARAMS,'training':TRAINING,'manifest_sha256':sha256(a.manifest),
                'seed_before_construction':True,'outer_test_used_for_new_selection':False,
                'historical_selection_information_limitation':m['historical_selection_limitation'],
                'smoke_validation_only':a.smoke,'cached_labels_used':False})
    if wb.settings.mode!='online':wb.finish(exit_code=1);raise RuntimeError('W&B online initialization failed')
    try:
        model=make_model(run['mode'],run['seed'])
        torch.set_float32_matmul_precision('medium')
        checkpoint=ModelCheckpoint(dirpath=ckpt,monitor=monitor,mode='min',save_top_k=1,save_last=True,
            save_weights_only=False,filename=run_id+'-best-{epoch:03d}-{step}')
        stopper=EarlyStopping(monitor=monitor,mode='min',patience=patience,min_delta=.001)
        effective_seconds=min(a.rollover_seconds,a.deadline_unix-time.time()) if a.deadline_unix is not None else a.rollover_seconds
        guard=EpochTimeGuard(effective_seconds)
        class EpochEvidence(Callback):
            def on_train_epoch_start(self,trainer,pl_module):self.started=time.monotonic()
            def on_train_epoch_end(self,trainer,pl_module):
                evidence={'epoch':int(trainer.current_epoch),'optimizer_updates':int(trainer.global_step),
                          'epoch_seconds':time.monotonic()-self.started,'gpu_peak_bytes':int(torch.cuda.max_memory_allocated())}
                with (out/'epoch_evidence.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(evidence)+'\n')
                wb.log({'evidence/'+k:v for k,v in evidence.items()})
        callbacks=[checkpoint,LearningRateMonitor(logging_interval='epoch'),stopper,
                   EpochRNGState(train_generator,identity=identity),EpochEvidence(),guard]
        atomic_json(out/'config.json',{'protocol':TAG,**run,'params':PARAMS,'training':TRAINING,
            'smoke':a.smoke,'manifest_sha256':sha256(a.manifest),'wandb_url':wb.url,'wandb_run_id':wb.id,'wandb_mode':wb.settings.mode,
            'num_workers':a.num_workers,'rollover_seconds':a.rollover_seconds,'cached_labels_used':False,
            'effective_epoch_settings':{'min_epochs':min_epochs,'max_epochs':max_epochs,'patience':patience}})
        trainer=Trainer(accelerator='gpu',devices=1,max_epochs=max_epochs,min_epochs=min_epochs,
            logger=[WandbLogger(experiment=wb,log_model=False),CSVLogger(save_dir=str(base/'local_logs'),name=run_id)],
            callbacks=callbacks,log_every_n_steps=100,enable_progress_bar=a.progress,
            enable_model_summary=False,deterministic=False,num_sanity_val_steps=0,default_root_dir=str(out))
        started=time.monotonic();torch.cuda.reset_peak_memory_stats();last=ckpt/'last.ckpt'
        finished=out/'TRAINING_FINISHED.json'
        if finished.is_file():complete=json.loads(finished.read_text())
        else:
            trainer.fit(model,train_dataloaders=loaders['training'],val_dataloaders=loaders['validation'],
                        ckpt_path=str(last) if last.is_file() else None)
            scientifically_complete=trainer.current_epoch>=max_epochs or (stopper.stopped_epoch>0 and trainer.current_epoch>=min_epochs)
            if guard.triggered and not scientifically_complete:
                if not last.is_file():raise RuntimeError('Rollover lacks resumable checkpoint')
                wb.summary.update(status='ROLLOVER',resume_checkpoint=str(last));return 75
            if not scientifically_complete:raise RuntimeError('Training stopped without completing the frozen protocol')
            complete={'best_checkpoint':checkpoint.best_model_path,'best_inner_validation_mae':float(checkpoint.best_model_score.detach().cpu()),
                      'epochs_completed':int(trainer.current_epoch),'optimizer_updates':int(trainer.global_step)}
            if not complete['best_checkpoint'] or not last.is_file():raise RuntimeError('Missing best/resumable checkpoint')
            atomic_json(finished,complete)
        partition='validation' if a.smoke else 'test'
        expected=loaders[partition].dataset.ids
        batches=trainer.predict(model,dataloaders=loaders[partition],ckpt_path=complete['best_checkpoint'],return_predictions=True)
        predictions=prediction_rows(batches,run,rows,expected,partition)
        prediction_path=out/('smoke_validation_predictions.csv' if a.smoke else 'source_holdout_predictions.csv')
        write_csv(prediction_path,predictions)
        metrics={t:sum(r['absolute_error'] for r in predictions if r['task']==t)/sum(r['task']==t for r in predictions)
                 for t in sorted({r['task'] for r in predictions})}
        payload={'status':'SMOKE_COMPLETE' if a.smoke else 'COMPLETE','protocol':TAG,**run,**complete,
                 'manifest_sha256':sha256(a.manifest),'prediction_file':str(prediction_path),
                 'prediction_sha256':sha256(prediction_path),'best_checkpoint_sha256':sha256(complete['best_checkpoint']),
                 'resume_checkpoint':str(last),'resume_checkpoint_sha256':sha256(last),
                 'config_sha256':sha256(out/'config.json'),'partition':partition,'endpoint_mae':metrics,
                 'prediction_count':len(predictions),'outer_test_evaluated':not a.smoke,
                 'outer_test_used_for_new_selection':False,'wandb_mode':wb.settings.mode,'wandb_run_id':wb.id,'wandb_url':wb.url,
                 'runtime_seconds_final_process':time.monotonic()-started,'max_gpu_memory_allocated_bytes':int(torch.cuda.max_memory_allocated()),
                 'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
                 'initialization_variation':'three shared seeds; report descriptively, not as three independent test cohorts'}
        atomic_json(out/'metrics.json',payload);wb.summary.update(payload)
        print(json.dumps({'status':payload['status'],'run_key':run['run_key'],'endpoint_mae':metrics}))
        return 0
    except BaseException:
        wb.finish(exit_code=1);raise
    finally:
        wb.finish()

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--run-index',type=int,choices=range(12),required=True)
    p.add_argument('--featurized-dir',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--num-workers',type=int,default=4);p.add_argument('--rollover-seconds',type=int,default=25200)
    p.add_argument('--deadline-unix',type=float)
    p.add_argument('--wandb-entity');p.add_argument('--smoke',action='store_true');p.add_argument('--progress',action='store_true')
    return p

if __name__=='__main__':raise SystemExit(execute(parser().parse_args()))
