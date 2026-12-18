"""Paired learning-time named-marker permutations, preserving marginal moments."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scipy import sparse
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from output_loss import fit,TiedAE,seed_all
from common import guard,save,digest,now
NAMES=['CLEC10A','CD1C']


def assignments(groups,selected,rng):
    ix=np.arange(len(groups))
    for donor in sorted(set(groups[selected])):
        rows=np.flatnonzero(selected&(groups==donor));ix[rows]=rng.permutation(rows)
    return ix


def transform(x,indices,draws):
    y=x.copy()
    for j,k in enumerate(indices):y[:,k]=x[draws[j],k]
    return y


def audit(root):
    out=HERE/'named_correlation';out.mkdir(exist_ok=False)
    obs_path=root/'data/raw/hca_observations.csv.gz';obs=pd.read_csv(obs_path,index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    paths=[Path(__file__),HERE/'NAMED_CORRELATION_V2_SPEC.md',obs_path,Path(fit.__code__.co_filename),HERE/'OUTPUT_LOSS_SPEC.md']
    dependencies=[Path(TiedAE.forward.__code__.co_filename),Path(seed_all.__code__.co_filename),Path(guard.__code__.co_filename)]
    factual=json.loads((HERE/'output_loss/START.json').read_text())
    for p in dependencies:assert digest(p)==factual['input_hashes'][str(p.relative_to(root))]
    paths += dependencies+[HERE/'output_loss/START.json']
    records=[]
    for f in range(3):
        data=root/f'data/processed/fold_{f}';x=sparse.load_npz(data/'expression_log1p.npz')
        meta=json.loads((data/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        genes=pd.read_csv(data/'genes.csv',index_col=0).gene_symbols.to_numpy()
        indices=np.array([np.flatnonzero(genes==name).item() for name in NAMES]);assert np.isin(indices,markers).all()
        paths += [data/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
        pool=np.load(HERE/f'readout_pool/fold_{f}.npz')['n500'];paths.append(HERE/f'readout_pool/fold_{f}.npz')
        for s in range(5):
            sample=data/f'samples_seed_{s}.npz';a=np.load(sample);rr=a['low'];paths.append(sample)
            assert not np.isin(pool,rr).any()
            selected=labels[rr]=='cDC2';assert selected.sum()==100
            draws=np.array([assignments(donors[rr],selected,np.random.default_rng(np.random.SeedSequence([947211,f,s,j]))) for j in range(2)])
            train=x[rr].toarray();shuffled=transform(train,indices,draws)
            unchanged=np.ones(train.shape[1],bool);unchanged[indices]=False
            np.testing.assert_array_equal(train[:,unchanged],shuffled[:,unchanged]);np.testing.assert_array_equal(train[~selected],shuffled[~selected])
            checks=[]
            for j,k in enumerate(indices):
                for donor in np.unique(donors[rr][selected]):
                    mask=selected&(donors[rr]==donor)
                    np.testing.assert_array_equal(np.sort(train[mask,k]),np.sort(shuffled[mask,k]))
                for weights in [np.ones(len(rr)),a['weights']]:
                    w=weights.astype(float)/weights.sum();mu=w@train[:,k];nu=w@shuffled[:,k]
                    np.testing.assert_allclose(mu,nu,atol=1e-12)
                    np.testing.assert_allclose(w@(train[:,k]**2),w@(shuffled[:,k]**2),atol=1e-10)
                    np.testing.assert_allclose(w@((train[:,k]-mu)**2),w@((shuffled[:,k]-nu)**2),atol=1e-10)
                before=[];after=[];external_before=[];external_after=[]
                for donor in np.unique(donors[rr][selected]):
                    mask=selected&(donors[rr]==donor);a0=train[mask][:,markers].astype(float);a1=shuffled[mask][:,markers].astype(float)
                    pos=np.flatnonzero(markers==k).item()
                    before.append(np.cov(a0,rowvar=False,ddof=0)[pos]);after.append(np.cov(a1,rowvar=False,ddof=0)[pos])
                    other=np.setdiff1d(np.arange(train.shape[1]),markers)
                    context=train[mask][:,other].astype(float);context-=context.mean(0)
                    oldgene=train[mask,k].astype(float);newgene=shuffled[mask,k].astype(float)
                    external_before.append((oldgene-oldgene.mean())@context/len(context))
                    external_after.append((newgene-newgene.mean())@context/len(context))
                checks.append(dict(gene=NAMES[j],moved_fraction=float(np.mean(draws[j,selected]!=np.flatnonzero(selected))),
                    changed_value_fraction=float(np.mean(train[selected,k]!=shuffled[selected,k])),
                    covariance_before=np.mean(before,axis=0),covariance_after=np.mean(after,axis=0),
                    external_covariance_before=np.mean(external_before,axis=0),external_covariance_after=np.mean(external_after,axis=0)))
            path=out/f'f{f}_s{s}_assignments.npz';np.savez_compressed(path,rows=rr,indices=indices,draws=draws)
            records.append(dict(fold=f,seed=s,assignment_sha256=digest(path),checks=checks))
    save(out/'AUDIT.json',dict(status='complete',utc=now(),records=records,input_hashes={str(p.relative_to(root)):digest(p) for p in paths}))


def run(root):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1' and torch.cuda.is_available()
    torch.set_num_threads(2);torch.set_num_interop_threads(2);torch.cuda.set_per_process_memory_fraction(.25)
    out=HERE/'named_correlation';a=json.loads((out/'AUDIT.json').read_text());assert a['status']=='complete'
    assert not (out/'START.json').exists()
    assert all(digest(root/p)==h for p,h in a['input_hashes'].items())
    save(out/'START.json',dict(utc=now(),audit_sha256=digest(out/'AUDIT.json')));runs=[]
    for f in range(3):
        data=root/f'data/processed/fold_{f}';x=sparse.load_npz(data/'expression_log1p.npz');part=np.load(data/'partitions.npz')
        meta=json.loads((data/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2']);val=x[part['validation']].toarray()
        for s in range(5):
            path=out/f'f{f}_s{s}_assignments.npz';rec=next(r for r in a['records'] if (r['fold'],r['seed'])==(f,s))
            assert digest(path)==rec['assignment_sha256'];arr=np.load(path);train=transform(x[arr['rows']].toarray(),arr['indices'],arr['draws'])
            weights=np.load(data/f'samples_seed_{s}.npz')['weights']
            for m in [0,1]:
                dest=out/f'f{f}_s{s}_m{m}';metadata=dict(fold=f,seed=s,m=m,named_spec_sha256=digest(HERE/'NAMED_CORRELATION_V2_SPEC.md'),assignment_sha256=digest(path))
                fit(train,val,weights,markers,s,m,0,dest,metadata,gate=out/'TIMING_GATE.json' if not runs else None)
                old=HERE/f'output_loss/f{f}_s{s}_m{m}_c0'
                for key in ['W','b']:np.testing.assert_array_equal(np.load(dest/'checkpoint_0000.npz')[key],np.load(old/'checkpoint_0000.npz')[key])
                assert json.loads((dest/'ORDER_HASHES.json').read_text())==json.loads((old/'ORDER_HASHES.json').read_text())
                runs.append(metadata|dict(run=str(dest.relative_to(root))))
                save(out/'PROGRESS.json',dict(utc=now(),completed=len(runs),total=30,runs=runs))
    assert all(digest(root/p)==h for p,h in a['input_hashes'].items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),runs=runs,input_hashes=a['input_hashes']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('mode',choices=['audit','run']);a=p.parse_args()
    (audit if a.mode=='audit' else run)(guard(a.root))
