"""Re-score selected forty-seed marrow checkpoints without altering the study.
From the Jarvis project root, pipe this file to the project Python. Save stdout
as generated/marrow_replay.json. Only per-donor aggregates leave the server.
"""
import os
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import json,sys,hashlib
import numpy as np, pandas as pd
from scipy import sparse
from scipy.spatial import cKDTree
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=Path('primary_resolution_2026-11-15')
receipt=json.loads((old/'FITS_DONE.json').read_text())
hashes={r['run']:r['selected_sha256'] for r in receipt['fits']}
scores={r['source_run']:r['scores_sha256'] for r in receipt['readouts']}
assert len(hashes)==360 and len(scores)==240
raw=Path('data/raw/hca_observations.csv.gz')
lock=json.loads((old/'LOCK.json').read_text())['hashes']
assert digest(raw)==lock[str(raw)]
obs=pd.read_csv(raw,index_col=0,low_memory=False)
label=obs.AuthorCellType.to_numpy()
dn=obs.donor_id.to_numpy()
def classify(z):
    scaler=StandardScaler().fit(z[probe])
    clf=LogisticRegression(C=1.,solver='lbfgs',max_iter=4000,tol=1e-7)
    clf.fit(scaler.transform(z[probe]),labels[probe]=='cDC2')
    assert clf.n_iter_.max()<4000
    return clf.decision_function(scaler.transform(z))
def counts(s,z=None):
    nv=s[val[labels[val]!='cDC2']]
    cut=np.partition(-nv,len(nv)//100)[len(nv)//100]*-1
    assert (nv>cut).sum()<=len(nv)*.01
    records=[]
    for d,idx in enumerate(test):
        y=labels[idx]=='cDC2'
        pred=s[idx]>cut
        pre=labels[idx]=='Pre-cDC'
        mono=labels[idx]=='CD14 Mono'
        ok=y|pre
        fp=~y&pred
        r=dict(d=d,n=int(y.sum()),neg=int((~y).sum()),ap=average_precision_score(y,s[idx]),
               ap_pre=average_precision_score(y[ok],s[idx][ok]),miss=int((~pred&y).sum()),
               fp=int(fp.sum()),cd14=int((mono&fp).sum()),prec=int((pre&fp).sum()),
               n_cd14=int(mono.sum()),n_pre=int(pre.sum()))
        if z is not None:
            q=z[idx]
            _,nn=cKDTree(q).query(q[y],k=16)
            # Remove self explicitly even in case of distance ties.
            self_id=np.flatnonzero(y)
            hit=nn==self_id[:,None]
            keep=(~hit)&(np.cumsum(~hit,axis=1)<=15)
            assert (keep.sum(1)==15).all()
            neigh=nn[keep]
            r.update(nn_cd14=float(mono[neigh].mean()),nn_pre=float(pre[neigh].mean()),nn_target=float(y[neigh].mean()))
        records.append(r)
    return dict(test=records,cut=float(cut),vn=len(nv),vfp=int((nv>cut).sum()))
result=dict(rows=[],expression=[],version=sklearn.__version__,fits_digest=digest(old/'FITS_DONE.json'))
seen=set()
for f in range(3):
    path=Path('data/processed')/f'fold_{f}'
    for p in ['partitions.npz','expression_log1p.npz','manifest.json']:
        assert digest(path/p)==lock[str(path/p)]
    xx=sparse.load_npz(path/'expression_log1p.npz').astype(float)
    splits=np.load(path/'partitions.npz')
    pr,va,te=(splits[t] for t in ['probe','validation','test'])
    assert len(pr)==500 and (label[pr]=='cDC2').sum()==100
    assert not set(dn[te])&(set(dn[va])|set(dn[pr])|set(dn[splits['train']])|seen)
    seen.update(dn[te])
    use=np.r_[pr,va,te]
    assert len(np.unique(use))==len(use)
    labels=label[use]
    probe=np.arange(len(pr))
    val=np.arange(len(pr),len(pr)+len(va))
    test=[np.flatnonzero(dn[use]==d) for d in json.loads((path/'manifest.json').read_text())['test_donors']]
    x=xx[use]
    # The expression calculation uses a sparse score transformation.
    sc=StandardScaler().fit(x[probe].toarray())
    clf=LogisticRegression(C=1.,solver='lbfgs',max_iter=4000,tol=1e-7).fit(sc.transform(x[probe].toarray()),labels[probe]=='cDC2')
    assert clf.n_iter_.max()<4000
    coef=clf.coef_[0]/sc.scale_
    result['expression'].append(dict(fold=f,**counts(x@coef+clf.intercept_[0]-sc.mean_@coef)))
    for seed in range(10000,10040):
        for arm in ('high','low','weighted'):
            tag=f'f{f}_s{seed}_d8_{arm}_relu'
            folder=old/'fits'/tag
            ck=folder/'selected.npz'
            assert digest(ck)==hashes[str(folder)]
            w=np.load(ck)['W'].astype(float)
            z=x@w.T
            r=dict(fold=f,seed=seed,arm=arm,checkpoint=hashes[str(folder)],**counts(classify(z),z))
            if arm!='weighted':
                saved=old/'readouts'/tag/'scores.npz'
                assert digest(saved)==scores[str(folder)]
                mlp=np.load(saved)['mlp'][use].reshape(-1)
                r['mlp']=counts(mlp)
            result['rows'].append(r)
    print('Fold',f,len(result['rows']),file=sys.stderr,flush=True)
assert len(seen)==8
json.dump(result,sys.stdout,allow_nan=False)
