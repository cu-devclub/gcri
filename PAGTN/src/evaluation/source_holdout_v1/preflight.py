#!/usr/bin/env python
"""Validate prepared data and environment without evaluating heldout outcomes."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import importlib
from protocol import TASKS,DATASET_SHA256,sha256,read_csv,validate_manifest,atomic_json
from prepare_manifest import require

def check_data(manifest):
    manifest=Path(manifest);m=validate_manifest(manifest);results={}
    for h,e in m['holdouts'].items():
        rows={int(r['row_id']):r for r in read_csv(manifest.parent/e['matrix'])}
        s=json.loads((manifest.parent/e['split']).read_text())
        train,val,test=[set(s[x]) for x in ('training_row_ids','validation_row_ids','test_row_ids')]
        require(not(train&val or train&test or val&test),'Row partition overlap')
        require(train|val|test==set(rows),'Unpartitioned matrix rows')
        require(s['matrix_sha256']==sha256(manifest.parent/e['matrix']),'Matrix/split hash mismatch')
        for field in ('inchi','smiles'):
            parts=[{rows[i][field] for i in ids} for ids in (train,val,test)]
            require(not(parts[0]&parts[1] or parts[0]&parts[2] or parts[1]&parts[2]),'Identity overlap: '+field)
        counts={name:{t:sum(int(rows[i][t]) for i in ids) for t in TASKS} for name,ids in [('training',train),('validation',val),('test',test)]}
        require(all(counts[p][t]>0 for p in ('training','validation') for t in TASKS),'Empty development endpoint')
        require(counts['test'][e['spec']['task']]==e['spec']['test_labels'],'Incorrect target holdout size')
        require(sum(counts['test'].values())==e['spec']['test_labels'],'Unexpected test endpoint labels')
        require(not(set(s['test_identity_excluded_row_ids'])&(train|val)),'Heldout identity leaked globally')
        audit=json.loads((manifest.parent/e['audit']).read_text())
        require(audit['partition_label_counts']==counts,'Reported counts differ')
        results[h]={'matrix_rows':len(rows),'counts':counts}
    return m,results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--featurized-dir',type=Path);p.add_argument('--runtime',action='store_true');p.add_argument('--online-check',action='store_true');p.add_argument('--report',type=Path)
    a=p.parse_args();m,results=check_data(a.manifest);report={'status':'PASS','manifest_sha256':sha256(a.manifest),'holdouts':results,'runtime_checked':a.runtime}
    if a.featurized_dir:
        cache=json.loads((a.featurized_dir/'manifest.json').read_text())
        require(cache['source_sha256']==DATASET_SHA256 and tuple(cache['task_order'])==TASKS and cache['rows']==45718,'Original graph manifest mismatch')
        requested=set()
        for e in m['holdouts'].values():requested.update(int(r['row_id']) for r in read_csv(a.manifest.parent/e['matrix']))
        available={int(p.stem) for p in a.featurized_dir.rglob('*.pt') if p.stem.isdigit()}
        require(requested<=available,'Graph cache is incomplete');report['cache_requested_graphs']=len(requested)
    if a.runtime:
        for name in ('torch','pandas','numpy','pytorch_lightning','dgl','dgllife','wandb'):
            mod=importlib.import_module(name);report.setdefault('versions',{})[name]=str(getattr(mod,'__version__','unknown'))
        import vendor.mtl_model,vendor.stl_model,vendor.lightning_state,data_adapter
    if a.online_check:
        import wandb
        run=wandb.init(project='GCRI-Source-Holdout-V1-Preflight',group='SOURCE_HOLDOUT_V1-PREFLIGHT',mode='online',job_type='cpu-auth-check')
        require(run.settings.mode=='online','W&B online authentication unavailable');report['online_tracking_verified']=True;run.finish()
    if a.report:atomic_json(a.report,report)
    print(json.dumps(report,indent=2))
