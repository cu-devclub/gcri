#!/usr/bin/env python
"""Paired source-holdout exports; seed-averaged metrics and descriptive fit variation."""
from __future__ import annotations
import argparse
import collections
import json
import math
from pathlib import Path
import random
import statistics
from protocol import SEEDS,read_csv,write_csv,validate_manifest,sha256,atomic_json
from status import check_run

def aggregate(manifest,output_root,destination,resamples=10000):
    m=validate_manifest(manifest);output_root=Path(output_root);destination=Path(destination)
    grouped=collections.defaultdict(dict);seed_metrics=[]
    for run in m['runs']:
        state=check_run(manifest,output_root,run)
        if state['status']!='COMPLETE':raise RuntimeError('Cannot aggregate incomplete/invalid run: '+str(state))
        rows=read_csv(output_root/'real'/'runs'/run['run_key']/'source_holdout_predictions.csv')
        rows=[r for r in rows if r['task']==run['evaluation_task']]
        seed_metrics.append({'holdout':run['holdout'],'mode':run['mode'],'seed':run['seed'],
            'task':run['evaluation_task'],'n':len(rows),'mae':statistics.mean(abs(float(r['y_true'])-float(r['y_pred'])) for r in rows)})
        for r in rows:grouped[(run['holdout'],int(r['row_id']),r['task'])][(run['mode'],run['seed'])]=r
    paired=[]
    for (h,rid,t),pred in sorted(grouped.items()):
        if set(pred)!={(mode,s) for mode in ('mtl','stl') for s in SEEDS}:raise RuntimeError('Seed/model predictions do not pair')
        truth={float(r['y_true']) for r in pred.values()}
        if len(truth)!=1:raise RuntimeError('Paired target values differ')
        y=truth.pop();row={'holdout':h,'row_id':rid,'inchi':next(iter(pred.values()))['inchi'],'task':t,'y_true':y}
        for mode in ('mtl','stl'):
            pp=[float(pred[(mode,s)]['y_pred']) for s in SEEDS]
            row[mode+'_prediction_seed_mean']=statistics.mean(pp)
            row[mode+'_prediction_seed_sd']=statistics.stdev(pp)
            row[mode+'_absolute_error']=abs(y-statistics.mean(pp))
            for s in SEEDS:row[f'{mode}_prediction_seed_{s}']=float(pred[(mode,s)]['y_pred'])
        row['absolute_error_difference_mtl_minus_stl']=row['mtl_absolute_error']-row['stl_absolute_error']
        paired.append(row)
    summaries=[]
    for h in m['holdouts']:
        cohort=[r for r in paired if r['holdout']==h];n=len(cohort);rng=random.Random(72)
        deltas=[r['absolute_error_difference_mtl_minus_stl'] for r in cohort]
        boot=sorted(statistics.mean(rng.choices(deltas,k=n)) for _ in range(resamples))
        summary={'holdout':h,'task':cohort[0]['task'],'n_test_molecules':n,
            'seed_averaged_prediction_mtl_mae':statistics.mean(r['mtl_absolute_error'] for r in cohort),
            'seed_averaged_prediction_stl_mae':statistics.mean(r['stl_absolute_error'] for r in cohort),
            'difference_mtl_minus_stl':statistics.mean(deltas),'bootstrap_95_low':boot[int(.025*(resamples-1))],
            'bootstrap_95_high':boot[int(.975*(resamples-1))],
            'interval_scope':'paired molecule bootstrap conditional on the three fitted models per arm; no source-population inference'}
        for mode in ('mtl','stl'):
            values=[r['mae'] for r in seed_metrics if r['holdout']==h and r['mode']==mode]
            summary[mode+'_seed_specific_mae_mean']=statistics.mean(values);summary[mode+'_seed_specific_mae_sd']=statistics.stdev(values)
        summaries.append(summary)
    destination.mkdir(parents=True,exist_ok=True)
    write_csv(destination/'paired_seed_averaged_predictions.csv',paired)
    write_csv(destination/'seed_specific_metrics.csv',seed_metrics)
    write_csv(destination/'source_holdout_summary.csv',summaries)
    atomic_json(destination/'aggregation_provenance.json',{'status':'COMPLETE','manifest_sha256':sha256(manifest),
        'resamples':resamples,'bootstrap_seed':72,'seeds':SEEDS,'fits':12,
        'scope':'Two exploratory targeted source cohorts; MP-K combines column/source/cohort changes; MP-VDK holds recorded column identity constant',
        'historical_selection_limitation':m['historical_selection_limitation'],'summaries':summaries})
    print(json.dumps(summaries,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--destination',type=Path,required=True)
    p.add_argument('--resamples',type=int,default=10000);a=p.parse_args()
    if a.resamples<1000:raise ValueError('Use at least 1,000 paired bootstrap resamples')
    aggregate(a.manifest,a.output_root,a.destination,a.resamples)
