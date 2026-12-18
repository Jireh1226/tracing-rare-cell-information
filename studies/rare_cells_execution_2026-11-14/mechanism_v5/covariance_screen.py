"""Training-only mixture accounting and fixed block-permutation checks."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import guard,digest,save,now


def decompose(m,c,groups,target,weights):
    weights=np.asarray(weights,float);weights=weights/weights.sum()
    mean_m=weights@m;mean_c=weights@c
    second=(m*weights[:,None]).T@c;total=second-np.outer(mean_m,mean_c)
    rare=np.zeros_like(total);other=np.zeros_like(total);between=np.zeros_like(total)
    for group in np.unique(groups):
        ix=groups==group;mass=weights[ix].sum();w=weights[ix]/mass
        mm=w@m[ix];cc=w@c[ix]
        within=(m[ix]*w[:,None]).T@c[ix]-np.outer(mm,cc)
        assert np.unique(target[ix]).size==1
        if target[ix][0]:rare+=mass*within
        else:other+=mass*within
        between+=mass*np.outer(mm-mean_m,cc-mean_c)
    np.testing.assert_allclose(total,rare+other+between,atol=1e-11,rtol=1e-10)
    return dict(total=total,rare_within=rare,other_within=other,between=between,second_moment=second)


def permutation(groups,seed):
    rng=np.random.default_rng(seed);p=np.arange(len(groups))
    for g in np.unique(groups):
        ix=np.flatnonzero(groups==g);p[ix]=rng.permutation(ix)
    return p


def run(root):
    out=HERE/'covariance';out.mkdir(exist_ok=True)
    assert not (out/'START.json').exists()
    paths=[Path(__file__),HERE/'COVARIANCE_SCREEN.md',root/'data/raw/hca_observations.csv.gz']
    for f in range(3):
        d=root/f'data/processed/fold_{f}'
        paths += [d/n for n in ['expression_log1p.npz','partitions.npz','manifest.json']]
        paths += [d/f'samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths};save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    rows=[];checks=[]
    for f in range(3):
        d=root/f'data/processed/fold_{f}';x=sparse.load_npz(d/'expression_log1p.npz')
        meta=json.loads((d/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        other=np.setdiff1d(np.arange(x.shape[1]),markers);part=np.load(d/'partitions.npz')
        for seed in range(5):
            sample=np.load(d/f'samples_seed_{seed}.npz');rr=sample['low']
            assert not np.isin(rr,np.r_[part['probe'],part['validation'],part['test']]).any()
            m=x[rr][:,markers].toarray().astype(float);c=x[rr][:,other].toarray().astype(float)
            labels=obs.AuthorCellType.to_numpy()[rr];target=labels=='cDC2'
            tags=np.array([str(a)+'|'+str(b) for a,b in zip(obs.donor_id.to_numpy()[rr],labels)])
            p=permutation(tags,193000+f*100+seed);pr=np.where(target,p,np.arange(len(rr)))
            assert not np.any(tags[p]!=tags) and not np.any(tags[pr]!=tags)
            saved=dict(rows=rr,permutation_all=p,permutation_rare=pr);delta={}
            for condition,w in [('low',np.ones(len(rr))),('weighted',sample['weights'])]:
                baseline=None
                for intervention,index in [('factual',np.arange(len(rr))),('rare_only',pr),('all_types',p)]:
                    matrices=decompose(m[index],c,tags,target,w)
                    if baseline is None:baseline=matrices
                    if intervention=='rare_only':
                        np.testing.assert_allclose(matrices['other_within'],baseline['other_within'],atol=1e-12)
                        np.testing.assert_allclose(matrices['between'],baseline['between'],atol=1e-11)
                        delta[condition]=matrices['total']-baseline['total']
                    for component,value in matrices.items():
                        singular=np.linalg.svd(value,compute_uv=False)
                        change=value-baseline[component]
                        rows.append(dict(fold=f,seed=seed,condition=condition,intervention=intervention,component=component,
                            frobenius=float(np.linalg.norm(value)),change_frobenius=float(np.linalg.norm(change)),
                            leading_singular=float(singular[0]),top8_squared_mass=float(np.square(singular[:8]).sum()),
                            squared_mass=float(np.square(singular).sum())))
                        saved[f'{condition}_{intervention}_{component}']=value
            np.testing.assert_allclose(delta['weighted'],10*delta['low'],atol=2e-9,rtol=1e-6)
            checks.append(dict(fold=f,seed=seed,rare_rows=int(target.sum()),rare_moved=float(np.mean(pr[target]!=np.arange(len(rr))[target])),
                all_moved=float(np.mean(p!=np.arange(len(rr)))),stratum_sizes={str(g):int((tags==g).sum()) for g in np.unique(tags)}))
            np.savez_compressed(out/f'f{f}_s{seed}.npz',**saved)
            print(json.dumps(dict(fold=f,seed=seed,status='complete')),flush=True)
    pd.DataFrame(rows).to_csv(out/'statistics.csv',index=False);save(out/'support.json',checks)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),input_hashes=hashes,rows=len(rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
