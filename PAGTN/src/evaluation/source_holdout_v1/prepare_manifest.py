#!/usr/bin/env python
"""CPU-only reconstruction, global source/identity purge and frozen 12-fit inventory."""
from __future__ import annotations
import argparse
import collections
import csv
import gzip
import json
import math
from pathlib import Path
from protocol import (SCHEMA,TAG,DATASET_SHA256,TASKS,DISPLAY_TASKS,SEEDS,PARAMS,TRAINING,
                      HOLDOUTS,sha256,atomic_json,read_csv,write_csv,norm_doi,key,frozen_sources,catalogue_sha256)

def require(condition,message):
    if not condition:raise RuntimeError(message)

def identity_groups(rows):
    parent={int(r['row_id']):int(r['row_id']) for r in rows}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    seen={}
    for r in rows:
        i=int(r['row_id'])
        for field in ('inchi','smiles'):
            value=r[field].strip();require(bool(value),'Missing molecular identity')
            token=(field,value)
            if token in seen:parent[find(i)]=find(seen[token])
            else:seen[token]=i
    groups=collections.defaultdict(list)
    for i in parent:groups[find(i)].append(i)
    return sorted((sorted(v) for v in groups.values()),key=lambda v:v[0])

def partition_development(rows,seed=72,fraction=.2):
    """Deterministic availability-only group split; no RI values enter assignments."""
    import hashlib
    by_id={int(r['row_id']):r for r in rows}
    groups=identity_groups(rows)
    def rank(g):
        identity='|'.join(sorted(by_id[i]['inchi'] for i in g))
        return hashlib.sha256(f'{seed}|{identity}'.encode()).hexdigest()
    groups.sort(key=rank)
    target=round(len(rows)*fraction);valid=set();n=0
    for g in groups:
        if n>=target:break
        valid.update(g);n+=len(g)
    def counts(ids):return {t:sum(int(by_id[i][t]) for i in ids) for t in TASKS}
    all_ids=set(by_id)
    for task in TASKS:
        for want_valid in (True,False):
            selected=valid if want_valid else all_ids-valid
            if counts(selected)[task]:continue
            donor=all_ids-selected;donor_counts=counts(donor)
            for g in groups:
                if not set(g)<=donor or not any(int(by_id[i][task]) for i in g):continue
                gc={t:sum(int(by_id[i][t]) for i in g) for t in TASKS}
                if any(donor_counts[t]-gc[t]<=0 for t in TASKS):continue
                if want_valid:valid.update(g)
                else:valid.difference_update(g)
                break
            else:raise RuntimeError('Cannot preserve train/validation coverage for '+task)
    train=all_ids-valid
    require(all(counts(train)[t]>0 and counts(valid)[t]>0 for t in TASKS),'Empty endpoint after availability-only split')
    return sorted(train),sorted(valid)

def load_observations(nist,midpolar):
    obs=[]
    for r in read_csv(nist):
        obs.append({'id':r['measurement_id'],'origin':'nist','inchi':r['inchi'],'task':r['endpoint'],
                    'ri':float(r['ri_value']),'reference':r['Reference'].strip(),
                    'publication_key':r['publication_key'].strip(),'doi':'','column':r['Active phase']})
    for r in read_csv(midpolar):
        obs.append({'id':'MP-'+r['audit_raw_csv_row'],'origin':'midpolar','inchi':r['audit_inchi'],
                    'task':r['audit_endpoint'],'ri':float(r['audit_ri_value']),
                    'reference':r['paper_name'].strip(),'publication_key':norm_doi(r['audit_source_doi']),
                    'doi':norm_doi(r['audit_source_doi']),'column':r['audit_column']})
    return obs

def aggregate(obs):
    values=collections.defaultdict(list)
    for r in obs:values[(r['inchi'],r['task'])].append(r['ri'])
    return {k:(math.fsum(v)/len(v),len(v)) for k,v in values.items()}

def alias_matches(obs,holdout,aliases):
    doi=HOLDOUTS[holdout]['doi']
    if obs['doi']==doi:return True
    for a in aliases:
        if a['holdout_id']!=holdout or a['match_status']!='verified_match':continue
        if (a.get('nist_reference','') and obs['reference']==a['nist_reference']) or (
            a.get('nist_publication_key','') and obs['publication_key']==a['nist_publication_key']):return True
    return doi in norm_doi(obs['reference'])

def materialize(row,means,test_task=None):
    r=dict(row)
    for t in TASKS:
        v=means.get((r['inchi'],t)) if test_task is None or t==test_task else None
        r[t]=int(v is not None);r[t+'_value']=v[0] if v else ''
    return r

def build(dataset,nist,midpolar,crosswalk,output):
    paths={k:Path(v).resolve() for k,v in {'dataset':dataset,'nist_provenance':nist,'midpolar_provenance':midpolar,'verified_source_alias_crosswalk':crosswalk}.items()}
    inputs={k:{'path':str(p),'sha256':sha256(p),'bytes':p.stat().st_size} for k,p in paths.items()}
    require(inputs['dataset']['sha256']==DATASET_SHA256,'Unexpected original eight-task matrix')
    output=Path(output).resolve();require(not (output/'manifest.json').exists(),'Prepared manifest exists; use a new output directory')
    original=read_csv(paths['dataset'])
    require(len(original)==45718,'Expected 45,718 original identities')
    for i,r in enumerate(original):r['row_id']=i
    by_inchi={r['inchi']:r for r in original}
    require(len(by_inchi)==len(original),'Repeated InChI in original matrix')
    aliases=read_csv(paths['verified_source_alias_crosswalk'])
    for h in HOLDOUTS:
        aa=[a for a in aliases if a['holdout_id']==h]
        require(bool(aa),'No verified crosswalk outcome for '+h)
        require(all(a['match_status'] in ('verified_match','verified_no_match') for a in aa),'Unresolved potential source alias: '+h)
        require(all(a.get('evidence','').strip() for a in aa),'Missing source-alias evidence')
    obs=load_observations(paths['nist_provenance'],paths['midpolar_provenance'])
    require(len(obs)==146503+337,'Unexpected provenance observation count')
    require(all(o['inchi'] in by_inchi and o['task'] in TASKS for o in obs),'Unknown provenance identity or endpoint')
    baseline=aggregate(obs);verified=0
    for r in original:
        for t in TASKS:
            value=baseline.get((r['inchi'],t))
            require(bool(value)==bool(int(r[t])),'Provenance label mask mismatch')
            if value:
                require(math.isclose(value[0],float(r[t+'_value']),rel_tol=0,abs_tol=1e-8),'Original target mean did not reconstruct')
                verified+=1
    require(verified==56952,'Expected 56,952 reconstructed original targets')
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/'verified_source_alias_crosswalk.csv',aliases)
    unknown=collections.Counter(o['reference'] for o in obs if o['origin']=='nist' and not o['publication_key'])
    write_csv(output/'unknown_source_records.csv',[{'reference':r,'measurements':n,'policy':'excluded_from_development_before_reaggregation'} for r,n in unknown.items()],['reference','measurements','policy'])
    holdouts={};runs=[];summaries=[]
    all_groups=identity_groups(original)
    group_for={i:set(g) for g in all_groups for i in g}
    for h,spec in HOLDOUTS.items():
        test_obs=[o for o in obs if o['origin']=='midpolar' and o['doi']==spec['doi'] and o['task']==spec['task']]
        require(all(o['column']==spec['column'] for o in test_obs),'Unexpected heldout column')
        test_means=aggregate(test_obs);test_inchis={k[0] for k in test_means}
        require(len(test_means)==spec['test_labels'],'Unexpected source-specific test label count')
        test_core={int(by_inchi[i]['row_id']) for i in test_inchis}
        excluded_ids=set().union(*(group_for[i] for i in test_core))
        excluded_inchis={original[i]['inchi'] for i in excluded_ids}
        excluded_smiles={original[i]['smiles'] for i in excluded_ids}
        kept=[];decisions=[];reasons=collections.Counter()
        source_counts=collections.Counter()
        for o in obs:
            source=alias_matches(o,h,aliases)
            unknown_source=o['origin']=='nist' and not o['publication_key']
            identity=o['inchi'] in excluded_inchis or by_inchi[o['inchi']]['smiles'] in excluded_smiles
            flags=[name for name,v in (('heldout_publication',source),('heldout_molecular_identity',identity),('unknown_publication',unknown_source)) if v]
            reason=';'.join(flags) if flags else 'retained_development'
            reasons[reason]+=1
            if source:source_counts[o['origin']]+=1
            if not flags:kept.append(o)
            decisions.append({'observation_id':o['id'],'origin':o['origin'],'inchi':o['inchi'],'task':o['task'],
                              'ri_value':o['ri'],'Reference':o['reference'],'publication_key':o['publication_key'],
                              'doi':o['doi'],'column':o['column'],'decision':reason})
        means=aggregate(kept)
        development=[materialize(r,means) for r in original if int(r['row_id']) not in excluded_ids]
        zero_ids=[int(r['row_id']) for r in development if not any(int(r[t]) for t in TASKS)]
        development=[r for r in development if any(int(r[t]) for t in TASKS)]
        require(sum(int(r[spec['task']]) for r in development)==spec['remaining_target_labels_before_validation'],'Unexpected remaining midpolar target coverage')
        train,val=partition_development(development,TRAINING['split_seed'],TRAINING['validation_fraction'])
        test=[materialize(original[i],test_means,test_task=spec['task']) for i in sorted(test_core)]
        matrix=sorted(development+test,key=lambda r:int(r['row_id']))
        dest=output/h;dest.mkdir(exist_ok=True)
        fields=['row_id']+[k for k in original[0] if k!='row_id']
        write_csv(dest/'matrix.csv',matrix,fields)
        with gzip.open(dest/'record_selection_decisions.csv.gz','wt',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(decisions[0]));w.writeheader();w.writerows(decisions)
        split={'schema':SCHEMA,'holdout':h,'task_order':TASKS,'training_row_ids':train,'validation_row_ids':val,
               'test_row_ids':sorted(test_core),'test_identity_excluded_row_ids':sorted(excluded_ids),
               'zero_supervision_excluded_row_ids':zero_ids,'original_dataset_sha256':DATASET_SHA256,
               'matrix_sha256':sha256(dest/'matrix.csv'),'validation_selection_uses_target_values':False,
               'identity_policy':'full historical InChI plus exact historical RDKit canonical-SMILES ties; no new salt/tautomer collapse'}
        atomic_json(dest/'split.json',split)
        matrix_by_id={int(r['row_id']):r for r in matrix}
        counts={part:{t:sum(int(matrix_by_id[i][t]) for i in ids) for t in TASKS}
                for part,ids in [('training',train),('validation',val),('test',sorted(test_core))]}
        stats={'holdout':h,**spec,'development_molecules':len(development),'training_molecules':len(train),
               'validation_molecules':len(val),'test_molecules':len(test_core),'validation_fraction_actual':len(val)/len(development),
               'excluded_identity_molecules':len(excluded_ids),'zero_supervision_excluded_molecules':len(zero_ids),
               'record_decision_counts':dict(reasons),'globally_purged_publication_records_by_origin':dict(source_counts),
               'partition_label_counts':counts,'unknown_source_records_excluded':sum(unknown.values()),
               'source_disjointness_scope':'Verified publication labels/DOIs; unresolved original experimental ancestry and undocumented aliases remain limitations'}
        atomic_json(dest/'audit.json',stats)
        changes=[]
        for (inchi,t),(mean,n) in means.items():
            old=baseline[(inchi,t)]
            if n!=old[1] or abs(mean-old[0])>1e-10:
                changes.append({'row_id':by_inchi[inchi]['row_id'],'inchi':inchi,'task':t,'original_mean':old[0],
                                'purged_mean':mean,'change':mean-old[0],'original_n':old[1],'purged_n':n})
        write_csv(dest/'reaggregation_changes.csv',changes,['row_id','inchi','task','original_mean','purged_mean','change','original_n','purged_n'])
        holdouts[h]={'matrix':h+'/matrix.csv','split':h+'/split.json','audit':h+'/audit.json','spec':spec}
        for part,ids in [('training',train),('validation',val),('test',sorted(test_core))]:
            summaries.append({'holdout':h,'partition':part,'molecules':len(ids),**{t.replace('SP-','SNP-'):counts[part][t] for t in DISPLAY_TASKS}})
        for seed in SEEDS:
            for mode in ('mtl','stl'):runs.append({'run_index':len(runs),'pair_index':len(runs)//2,'run_key':key(h,mode,seed),'holdout':h,
                                          'mode':mode,'task':spec['task'] if mode=='stl' else None,'evaluation_task':spec['task'],'seed':seed})
    write_csv(output/'partition_counts.csv',summaries)
    require(all(sha256(paths[k])==v['sha256'] for k,v in inputs.items()),'A read-only input changed during build')
    artifacts={str(p.relative_to(output)).replace('\\','/'):sha256(p) for p in sorted(output.rglob('*')) if p.is_file()}
    sources=frozen_sources()
    manifest={'schema':SCHEMA,'protocol':TAG,'original_dataset_sha256':DATASET_SHA256,'inputs':inputs,
              'params':PARAMS,'training':TRAINING,'holdouts':holdouts,'seeds':SEEDS,'runs':runs,
              'artifacts':artifacts,'source_files':sources,'source_catalogue_sha256':catalogue_sha256(sources),'original_targets_reconstructed':verified,
              'scientific_scope':'Exploratory targeted publication-purged and molecule-disjoint stress tests, not nested independent model selection or general unseen-method validation',
              'historical_selection_limitation':'Frozen candidate 4 has historical dataset-level selection information; no retuning is performed for these holdouts',
              'unknown_publication_policy':'Remove blank publication-key NIST observations from development before reaggregation',
              'training_gpu_jobs_submitted':False}
    atomic_json(output/'manifest.json',manifest)
    print(json.dumps({'status':'PASS','manifest':str(output/'manifest.json'),'fits':len(runs),'reconstructed_targets':verified,'partition_counts':summaries},indent=2))
    return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('dataset','nist','midpolar','crosswalk','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();build(a.dataset,a.nist,a.midpolar,a.crosswalk,a.output)
