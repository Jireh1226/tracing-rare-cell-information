"""CPU-only exploratory replay from the project root. No neural model is refitted.
Run CUDA_VISIBLE_DEVICES=-1 bash scripts/run_jarvis_python.sh unit_audit_20261215/unit_audit.py
Writes aggregates, never cell identifiers. Each network has its own unit numbers.
"""
from pathlib import Path
import os
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"
import json, hashlib
import torch
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.metrics import average_precision_score as ap

out=Path(__file__).resolve().parent
base=Path('reproduction_20261118/output/hao')
hashes={}
def check(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576), b''):
            digest.update(chunk)
    hashes[str(path)]=digest.hexdigest()
    return path
def load(path):
    with np.load(check(path)) as z:
        return dict(z)
def state(path):
    params=torch.load(check(path),map_location='cpu',weights_only=True)
    return {k:v.numpy().astype(float) for k,v in params.items()}
def ap_drops(Y,score,terms):
    # Mean replacement on a signed coordinate, zero on a ReLU. All other
    # downstream terms stay fixed. Use raw decision scores for AP.
    a=float(ap(Y,score))
    return dict(ap=a, drop=[a-float(ap(Y,score-u)) for u in terms.T])
def on_rates(active,lab):
    return {g:active[lab==g].mean(0).tolist() for g in classes}

meta=load(base/'metadata.npz')
x=sparse.load_npz(check(base/'log_tcells.npz'))
ci={c:i for i,c in enumerate(meta['cell_id'])}
gi={c:i for i,c in enumerate(meta['gene_id'])}
classes=['gdT','CD8 TEM','MAIT']
records=[]
seen=set()
for fold in range(4):
    parent=base/'rarity_mechanism'/f'fold{fold}'
    split=load(parent/'split.npz')
    train,val,test=[np.array([ci[k] for k in split[n+'_cells']]) for n in ('training','validation','test')]
    dn=meta['donor'][test]
    assert not (set(dn)&(seen|set(meta['donor'][train])|set(meta['donor'][val])))
    seen.update(dn)
    gids=np.array([gi[k] for k in split['genes']])
    sub=x[np.r_[test,train]][:,gids].astype(float)
    marker=np.flatnonzero(meta['gene_symbol'][gids]=='TRDC').item()
    labels=meta['celltype.l2'][test]
    n=len(test)
    for arch,seed in [('relu',0),('relu',1),('relu',2),('linear',0)]:
        for condition in ['high','low','weighted']:
            unit=parent/f'{arch}_{seed}_{condition}'
            params=state(unit/'selected.pt')
            W=params['W']
            assert W.shape==(50,len(gids))
            sc=load(unit/'scale.npz')
            assert np.all(sc['variable'])
            z=sub@W.T
            a=(z-sc['mean'])/sc['scale']
            X=a[:n]
            # 1% and 5% tails of the signed hidden values from training donors.
            cut=np.quantile(a[n:],[.01,.05,.95,.99],axis=0)
            mlp=state(unit/'model_gdT_MLP.pt')
            pre=a@mlp['0.weight'].T+mlp['0.bias']
            h=np.maximum(pre,0)
            assert h.shape==(len(a),64)
            hcut=np.quantile(h[n:],[.95,.99],axis=0)
            logits={}
            contributions={}
            coef={}
            for target in ['gdT','MAIT']:
                lr=load(unit/f'model_{target}_logistic.npz')
                v=lr['coef'].ravel()
                coef[target]=v/sc['scale']
                contributions[target]=X*v
                logits[target]=X@v+lr['intercept'].item()
            logits['MLP']=h[:n]@mlp['2.weight'].ravel()+mlp['2.bias'].item()
            contributions['MLP']=h[:n]*mlp['2.weight'].ravel()
            error=0.
            for k in logits:
                name='gdT_MLP' if k=='MLP' else k+'_logistic'
                p=load(unit/f'predictions_{name}.npz')
                np.testing.assert_array_equal(p['cell_id'],split['test_cells'])
                np.testing.assert_array_equal(p['y'],labels==('gdT' if k=='MLP' else k))
                err=float(abs(expit(logits[k])-p['p'].ravel()).max())
                assert err<1e-4,err
                error=max(error,err)
            # Rotate the same code so that gdT logistic depends on one coordinate
            # and MAIT logistic on at most two. Rotate the MLP input and tied
            # decoder consistently. Reuse the original training centering.
            V=np.stack([coef[k] for k in ['gdT','MAIT']],axis=1)
            Q=np.linalg.qr(V,mode='complete')[0]
            assert np.linalg.matrix_rank(V)==2
            Z=z[:n]-sc['mean']
            rot=Z@Q
            vv=Q.T@V
            assert np.max(np.abs(vv[1:,0]))<1e-9 and np.max(np.abs(vv[2:,1]))<1e-9
            rotated=[np.max(abs(rot@vv-Z@V)),
                     np.max(abs(rot@(Q.T@(mlp['0.weight'].T/sc['scale'][:,None]))+mlp['0.bias']-pre[:n])),
                     np.max(abs((z[:20]@Q)@(Q.T@W)-z[:20]@W))]
            assert max(rotated)<1e-8
            # On the original learned axes, quantify how many units carry
            # marker weight. This can depend on the coordinate system.
            trdc_share=W[:,marker]**2 / (W[:,marker]@W[:,marker])
            for donor in sorted(set(dn)):
                take=dn==donor
                y=labels[take]
                assert set(classes).issubset(set(y))
                scores={k:ap_drops(y==('gdT' if k=='MLP' else k),logits[k][take],contributions[k][take]) for k in logits}
                means={g:X[take][y==g].mean(0).tolist() for g in classes}
                act={'relu':on_rates(h[:n][take]>0,y)}
                for tail,lo,hi,idx in [('1',0,3,1),('5',1,2,0)]:
                    act['high'+tail]=on_rates(X[take]>cut[hi],y)
                    act['low'+tail]=on_rates(X[take]<cut[lo],y)
                    act['relu_high'+tail]=on_rates(h[:n][take]>hcut[idx],y)
                records.append(dict(fold=fold,seed=seed,model=arch,arm=condition,donor=str(donor),
                    counts={k:int(sum(y==k)) for k in classes},rates=act,ap=scores,signed_mean=means,
                    trdc_share=trdc_share.tolist(),rotation_errors=[float(t) for t in rotated],probability_error=error))
            print(fold,arch,seed,condition,'validated',error,flush=True)
assert len(seen)==8 and len(records)==96
check(Path(__file__))
(out/'units.json').write_text(json.dumps(dict(rows=records,sha256=hashes),allow_nan=False)+'\n')
