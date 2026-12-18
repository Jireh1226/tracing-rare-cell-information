"""Read-only Jarvis replay of marker recovery and interference for the paired 8D encoders.
Run from the original project root through project Python with no GPU. Save stdout locally.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import numpy as np,json,hashlib
from scipy import sparse
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=Path('primary_resolution_2026-11-15')
new=Path('neuron_sharing_20261215')
rows=[]
for f in range(3):
    d=Path('data/processed')/f'fold_{f}'
    meta=json.loads((d/'manifest.json').read_text())
    assert digest(d/'partitions.npz')==meta['partitions_sha256'] and digest(d/'expression_log1p.npz')==meta['expression_sha256']
    ix=np.load(d/'partitions.npz')['test']
    chosen=np.sort(np.random.default_rng(5+f).permutation(ix)[:6000])
    x=sparse.load_npz(d/'expression_log1p.npz')[chosen].astype(float)
    ids=meta['panel_local']['cDC2']+meta['panel_local']['Pre-cDC']
    assert len(set(ids))==40
    xg=x[:,ids].toarray()
    var=xg.var(0)
    assert np.min(var)>0
    for seed in range(10000,10005):
        for a in ['high','low','weighted']:
            for m,root in [('original',old),('hidden',new)]:
                ck=root/'fits'/f'f{f}_s{seed}_d8_{a}_relu'/'checkpoint_0100.npz'
                p=np.load(ck)
                w,b=p['W'].astype(float),p['b'].astype(float)
                assert w.shape==(8,2000)
                h=x@w.T
                if m=='hidden':h=np.maximum(0,h)
                pred=np.maximum(h@w[:,ids]+b[ids],0)
                skill=1-((xg-pred)**2).mean(0)/var
                # Only the linear encoder maps each feature along a fixed column.
                # For the hidden-ReLU case return recovery alone.
                r=dict(fold=f,seed=seed,arm=a,model=m,fit=digest(ck),r2=skill.tolist())
                if m=='original':
                    v=w[:,ids]/np.linalg.norm(w[:,ids],axis=0)
                    cos=np.abs(v.T@v)
                    np.fill_diagonal(cos,0.)
                    r['abs_cos']=cos.tolist()
                rows.append(r)
print(json.dumps(rows,allow_nan=False))
