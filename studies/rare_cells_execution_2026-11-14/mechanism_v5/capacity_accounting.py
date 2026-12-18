"""Exact donor empirical-product capacity accounting; no predictive fitting."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
sys.path.insert(0,str(HERE.parent/'mechanism_v4'))
from common import guard,save,digest,now
from summarize_gates import interval


def covariance(x):
    x=np.asarray(x,float);a=x-x.mean(0)
    return a.T@a/len(a)


def account(q,C,variance):
    q=np.asarray(q,float);C=np.asarray(C,float)
    np.testing.assert_allclose(C,C.T,atol=1e-12)
    eigen=np.linalg.eigvalsh(C)
    assert eigen[0]>=-1e-12 and variance>=0
    p=float(q@q)
    assert 0<=p<=1+1e-12
    if variance==0 or p==0:
        return dict(p=p,variance=variance,capacity=np.nan if variance==0 else 0.,
                    boundary='zero_variance' if variance==0 else 'zero_column',
                    tau2=np.nan,eta=np.nan,log_odds=np.nan,logit_p=np.nan,log_eta=np.nan,
                    covariance_min_eigenvalue=float(eigen[0]),covariance_eigenvalues=eigen.tolist(),
                    tau_raw=np.nan,roundoff_clipped=False,orthogonal_rank=0)
    v=q/np.sqrt(p)
    U=np.linalg.svd(v[None,:],full_matrices=True)[2][1:].T
    A=U.T@C@U;b=U.T@C@v
    beta=np.linalg.pinv(A,hermitian=True)@b
    tau_raw=float(v@C@v-b@beta)
    assert tau_raw>=-1e-12
    # A tiny negative cancellation is an explicitly recorded boundary, not a log clip.
    tau=max(0.,tau_raw)
    R=float(p*variance/(p*variance+tau))
    direct=float(variance*q@np.linalg.pinv(C+variance*np.outer(q,q),hermitian=True)@q)
    np.testing.assert_allclose(R,direct,atol=1e-9,rtol=1e-8)
    boundary='unit_leverage' if p>=1 else 'zero_context_residual' if tau==0 else ''
    eta=tau/(1-p) if p<1 else np.nan
    logit=float(np.log(p)-np.log1p(-p)) if p<1 else np.nan
    le=float(np.log(eta)) if eta>0 and np.isfinite(eta) else np.nan
    lo=float(np.log(p*variance)-np.log(tau)) if tau>0 else np.nan
    if not boundary:np.testing.assert_allclose(lo,logit+np.log(variance)-le,atol=1e-10)
    return dict(p=p,variance=variance,capacity=R,direct_capacity=direct,
                boundary=boundary,tau2=tau,eta=eta,log_odds=lo,logit_p=logit,log_eta=le,
                tau_raw=tau_raw,roundoff_clipped=bool(tau_raw<0),
                covariance_min_eigenvalue=float(eigen[0]),covariance_eigenvalues=eigen.tolist(),
                orthogonal_rank=int(np.linalg.matrix_rank(A)) if A.size else 0)


def aggregate_components(g):
    assert g.donor.nunique()==8 and len(g)==8
    capacity_ok=bool(np.isfinite(g.capacity_change).all())
    logs_ok=bool(g.defined.all())
    row=dict(defined=logs_ok,defined_capacity=capacity_ok)
    row['capacity_change']=float(g.capacity_change.mean()) if capacity_ok else np.nan
    for m in ['allocation_log_change','context_log_change','log_odds_change']:
        row[m]=float(g[m].mean()) if logs_ok and np.isfinite(g[m]).all() else np.nan
    return row


def run(root):
    assert json.loads((HERE/'NAMED_DONE.json').read_text())['status']=='complete'
    receipt=json.loads((HERE/'named_scores/SUMMARY.json').read_text())
    assert receipt['status']=='complete'
    assert all(digest(root/p)==h for p,h in receipt['input_hashes'].items())
    assert all(digest(HERE/'named_scores'/p)==h for p,h in receipt['part_hashes'].items())
    out=HERE/'capacity_accounting';out.mkdir(exist_ok=False);(out/'moments').mkdir()
    paths=[Path(__file__),HERE/'CAPACITY_ACCOUNTING_SPEC.md',HERE/'named_scores/SUMMARY.json',
           Path(interval.__code__.co_filename),Path(guard.__code__.co_filename)]
    paths += [root/p for p in receipt['input_hashes']]
    paths += [HERE/'named_scores'/p for p in receipt['part_hashes'] if p.endswith('.npz')]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels=obs.AuthorCellType.to_numpy();donors=obs.donor_id.to_numpy();rows=[];started=time.monotonic()
    for f in range(3):
        d=root/f'data/processed/fold_{f}';x=sparse.load_npz(d/'expression_log1p.npz').astype(float)
        part=np.load(d/'partitions.npz');meta=json.loads((d/'manifest.json').read_text())
        tt=part['test'][labels[part['test']]=='cDC2']
        genes=pd.read_csv(d/'genes.csv',index_col=0).gene_symbols.to_numpy()
        names=['CLEC10A','CD1C'];ix=np.array([np.flatnonzero(genes==n).item() for n in names])
        y=x[tt][:,ix].toarray()
        for s in range(5):
            for training in ['factual','shuffled']:
                for priority in [0,1]:
                    name=f'f{f}_s{s}_{training}_p{priority}'
                    Q=np.load(HERE/'named_scores/parts'/f'{name}.npz')['Q']
                    np.testing.assert_allclose(Q@Q.T,np.eye(8),atol=1e-12)
                    z=np.asarray(x[tt]@Q.T);rest=z-y@Q[:,ix].T
                    for donor in meta['test_donors']:
                        use=donors[tt]==donor;Crest=covariance(rest[use]);variances=y[use].var(0)
                        np.savez_compressed(out/'moments'/f'{name}_{donor}.npz',Crest=Crest,
                            variances=variances,q=Q[:,ix],rows=tt[use])
                        for j,gene in enumerate(names):
                            other=1-j;C=Crest+variances[other]*np.outer(Q[:,ix[other]],Q[:,ix[other]])
                            rows.append(dict(fold=f,seed=s,training=training,priority=priority,
                                donor=donor,gene=gene)|account(Q[:,ix[j]],C,float(variances[j])))
                    assert time.monotonic()-started<3600,'CPU-stage wall cap exceeded'
    raw=pd.DataFrame(rows);keys=['fold','seed','priority','donor','gene']
    assert len(raw)==320 and not raw.duplicated(keys+['training']).any()
    raw.to_csv(out/'scores.csv',index=False)
    boundary=raw[raw.boundary!=''];boundary.to_csv(out/'boundaries.csv',index=False)
    a=raw[raw.training=='factual'];b=raw[raw.training=='shuffled']
    pair=a.merge(b,on=keys,suffixes=('_factual','_shuffled'),validate='one_to_one')
    np.testing.assert_allclose(pair.variance_factual,pair.variance_shuffled,atol=0,rtol=0)
    metrics=['capacity_change','allocation_log_change','context_log_change','log_odds_change']
    result=pair[keys].copy()
    result['capacity_change']=pair.capacity_shuffled-pair.capacity_factual
    result['allocation_log_change']=pair.logit_p_shuffled-pair.logit_p_factual
    result['context_log_change']=pair.log_eta_factual-pair.log_eta_shuffled
    result['log_odds_change']=pair.log_odds_shuffled-pair.log_odds_factual
    result['defined']=(pair.boundary_factual=='')&(pair.boundary_shuffled=='')
    valid=result.defined
    np.testing.assert_allclose(result.loc[valid,'log_odds_change'],result.loc[valid,'allocation_log_change']+
                               result.loc[valid,'context_log_change'],atol=1e-10)
    result.to_csv(out/'paired_components.csv',index=False)
    # Undefined donor components invalidate the corresponding aggregate, never silently drop.
    summaries=[];seedrows=[]
    for (priority,gene,s),g in result.groupby(['priority','gene','seed']):
        row=dict(priority=priority,gene=gene,seed=s)|aggregate_components(g)
        seedrows.append(row)
    seeds=pd.DataFrame(seedrows);seeds.to_csv(out/'seed_components.csv',index=False)
    for (priority,gene),g in seeds.groupby(['priority','gene']):
        for m in metrics:
            values=g.sort_values('seed')[m]
            summaries.append(dict(priority=priority,gene=gene,metric=m,defined=bool(np.isfinite(values).all()))|
                (interval(values) if np.isfinite(values).all() else dict(mean=None,low=None,high=None,n=5)))
    pd.DataFrame(summaries).to_csv(out/'contrasts.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),seconds=time.monotonic()-started,
        input_hashes=hashes,rows=len(raw),boundaries=len(boundary),
        output_hashes={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file() and p.name!='START.json'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
