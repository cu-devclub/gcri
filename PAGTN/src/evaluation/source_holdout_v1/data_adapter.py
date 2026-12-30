"""Use frozen historical graphs, never cached labels, for reaggregated source holdouts."""
from __future__ import annotations
import json
from pathlib import Path
import dgl
import torch
from torch.utils.data import Dataset,DataLoader
from protocol import TASKS,DATASET_SHA256,read_csv

class SourceDataset(Dataset):
    def __init__(self,rows,ids,graphs,mode,task):
        self.rows=rows;self.ids=ids;self.graphs=graphs;self.mode=mode;self.task=task
    def __len__(self):return len(self.ids)
    def __getitem__(self,index):
        rid=self.ids[index];r=self.rows[rid]
        meta={'row_id':rid,'inchi':r['inchi'],'InChI':r['inchi'],'smiles':r['smiles']}
        if self.mode=='stl':return self.graphs[rid],torch.tensor(float(r[self.task+'_value']),dtype=torch.float32),meta
        labels=torch.tensor([float(r[t+'_value']) if int(r[t]) else 0. for t in TASKS],dtype=torch.float32)
        masks=torch.tensor([int(r[t]) for t in TASKS],dtype=torch.float32)
        return self.graphs[rid],labels,masks,meta

def collate(batch):
    graphs=dgl.batch([b[0] for b in batch])
    meta={k:[b[-1][k] for b in batch] for k in batch[0][-1]}
    if len(batch[0])==3:return graphs,torch.stack([b[1] for b in batch]),meta
    return graphs,torch.stack([b[1] for b in batch]),torch.stack([b[2] for b in batch]),meta

def graph_index(cache,requested):
    cache=Path(cache);manifest=cache/'manifest.json'
    if not manifest.is_file():raise RuntimeError('Original graph cache manifest missing')
    m=json.loads(manifest.read_text())
    if m.get('source_sha256')!=DATASET_SHA256 or tuple(m.get('task_order',()))!=TASKS or m.get('rows')!=45718:
        raise RuntimeError('Graph cache source hash, task order or row count differs')
    paths={}
    for p in sorted(cache.rglob('*.pt')):
        if not p.stem.isdigit():raise RuntimeError('Unexpected graph cache filename: '+str(p))
        rid=int(p.stem)
        if rid in paths:raise RuntimeError('Duplicate graph cache row ID')
        if rid in requested:paths[rid]=p
    missing=set(requested)-set(paths)
    if missing:raise RuntimeError('Missing original cache graph IDs: '+str(sorted(missing)[:20]))
    return paths

def make_loaders(prepared,entry,run,cache,num_workers,smoke=False):
    prepared=Path(prepared)
    rows={int(r['row_id']):r for r in read_csv(prepared/entry['matrix'])}
    split=json.loads((prepared/entry['split']).read_text())
    parts={'training':split['training_row_ids'],'validation':split['validation_row_ids']}
    if not smoke:parts['test']=split['test_row_ids']
    if run['mode']=='stl':parts={k:[i for i in ids if int(rows[i][run['task']])] for k,ids in parts.items()}
    requested=set().union(*(set(ids) for ids in parts.values()))
    paths=graph_index(cache,requested);graphs={}
    for i in sorted(requested):
        # These trusted local project tensors contain DGL objects, so weights_only=False is intentional.
        try:d=torch.load(paths[i],map_location='cpu',weights_only=False)
        except TypeError:d=torch.load(paths[i],map_location='cpu')
        r=rows[i]
        if int(d.get('row_id',-1))!=i or str(d.get('smiles','')).strip()!=r['smiles'].strip():
            raise RuntimeError('Graph cache identity mismatch at row '+str(i))
        if str(d.get('InChI',d.get('inchi','')))!=r['inchi']:
            raise RuntimeError('Graph cache InChI mismatch at row '+str(i))
        g=d['graph']
        if g.ndata['x'].shape[1]!=94 or g.edata['edge_attr'].shape[1]!=42:
            raise RuntimeError('PAGTN graph feature dimensions changed')
        graphs[i]=g
    train_generator=torch.Generator().manual_seed(run['seed'])
    loaders={}
    for part,ids in parts.items():
        if not ids:raise RuntimeError('Empty '+part+' dataset')
        generator=train_generator if part=='training' else torch.Generator().manual_seed(run['seed']+1000003)
        loaders[part]=DataLoader(SourceDataset(rows,ids,graphs,run['mode'],run['task']),batch_size=32,
            shuffle=part=='training',num_workers=num_workers,persistent_workers=num_workers>0,
            collate_fn=collate,generator=generator)
    return loaders,train_generator,rows
