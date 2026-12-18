"""Sparsity sensitivity inspired by Kendiukhov (J Biomed Inform, 2026).
Exploratory adaptation of Bereska et al., TMLR 2025, eqs 6-8 and B.2.
Train small diagnostic dictionaries only. All source encoders stay fixed.
CPU. Run from project root using scripts/run_jarvis_python.sh.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
from pathlib import Path
import json,hashlib,time
import numpy as np
import torch
from scipy import sparse
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
base=Path('reproduction_20261118/output/hao')
out=Path(__file__).resolve().parent
seeds=[610,611,612]
N=2048
start=time.monotonic()
allrows=[]
files={}
def checked(p):
    with open(p,'rb') as fd:
        h=hashlib.sha256()
        for part in iter(lambda: fd.read(1048576),b''):h.update(part)
    files[str(p)]=h.hexdigest()
    return p
def evaluate(train,test,tag,D=200,penalty=1.0):
    assert train.shape==(N,50) and test.shape[1]==50
    # Subtract a training offset, normalize by a scalar RMS so rotations are immaterial.
    center=train.mean(0)
    scale=float(np.sqrt(((train-center)**2).mean()))
    X=torch.tensor((train-center)/scale,dtype=torch.float32)
    Y=torch.tensor((test-center)/scale,dtype=torch.float32)
    l=len(seeds)
    streams=[torch.Generator().manual_seed(s) for s in seeds]
    W=torch.nn.Parameter(torch.stack([(torch.rand((D,50),generator=g)*2-1)/np.sqrt(50) for g in streams]))
    b=torch.nn.Parameter(torch.zeros((l,1,D)))
    opt=torch.optim.Adam([W,b],lr=.001)
    last=[]
    for epoch in range(300):
        shuf=torch.stack([torch.randperm(N,generator=g) for g in streams])
        batches=X[shuf].split(128,dim=1)
        for x in batches:
            opt.zero_grad(set_to_none=True)
            h=torch.relu(torch.bmm(x,W.transpose(1,2))+b)
            rec=torch.bmm(h,W)
            loss=((rec-x).square().sum(2)+penalty*h.sum(2)).mean(1).sum()
            loss.backward()
            opt.step()
        if epoch==0 or epoch==299: last.append(float(loss.detach())/l)
    with torch.no_grad():
        for i,seed in enumerate(seeds):
            h=torch.relu(Y@W[i].T+b[i])
            rec=h@W[i]
            mass=h.double().sum(0).numpy()
            assert (mass>0).any()
            p=mass[mass>0]/mass.sum()
            F=float(np.exp(-(p*np.log(p)).sum()))
            r2=1-float((Y-rec).square().sum()/Y.square().sum())
            assert np.isfinite(F+r2) and F<=D+1e-6
            allrows.append(dict(tag=tag,seed=seed,train_n=N,test_n=len(test),width=D,penalty=penalty,
                F=F,ratio=F/50,variance_recovered=r2,active=float((h>0).float().sum(1).mean()),
                train_scale=scale,activation_mass=mass.tolist()))
    print(tag,D,penalty,[round(r['F'],1) for r in allrows[-l:]],
          [round(r['variance_recovered'],3) for r in allrows[-l:]],last,round(time.monotonic()-start,1),flush=True)
    (out/'sensitivity_progress.json').write_text(json.dumps(allrows,allow_nan=False))
rng=np.random.default_rng(20261215)
# Known-generator controls. The first two have exactly 50 independent sources,
# the third has 100 independent sparse inputs mixed onto 50 dimensions.
for tag in ['normal50','sparse50','sparse100']:
    m=100 if tag=='sparse100' else 50
    X=rng.normal(size=(N+8192,m)) if tag=='normal50' else rng.random((N+8192,m))*(rng.random((N+8192,m))<.03)
    if tag=='sparse100':
        w=rng.normal(size=(m,50))
        X=X@(w/np.linalg.norm(w,axis=1,keepdims=True))
    evaluate(X[:N],X[N:],tag)

meta=dict(np.load(checked(base/'metadata.npz')))
ci={c:i for i,c in enumerate(meta['cell_id'])}
gi={g:i for i,g in enumerate(meta['gene_id'])}
x=sparse.load_npz(checked(base/'log_tcells.npz'))
seen=set()
for f in range(4):
    parent=base/'rarity_mechanism'/f'fold{f}'
    split=dict(np.load(checked(parent/'split.npz')))
    train,val,test=[np.array([ci[k] for k in split[n+'_cells']]) for n in ('training','validation','test')]
    dn=set(meta['donor'][test])
    assert not dn & (seen|set(meta['donor'][train])|set(meta['donor'][val]))
    seen.update(dn)
    # Common training subsample for both representations and all conditions of this fold.
    t=np.random.default_rng(201215+f).choice(train,N,replace=False)
    xx=x[np.r_[t,test]][:,[gi[k] for k in split['genes']]].astype(float)
    for c in ['high','low','weighted']:
        W=torch.load(checked(parent/f'relu_0_{c}'/'selected.pt'),weights_only=True,map_location='cpu')['W'].numpy().astype(float)
        P=np.load(checked(parent/f'linear_0_{c}'/'pca_reference.npz'))['components'].astype(float)
        assert W.shape==P.shape==(50,xx.shape[1])
        for name,w in [('relu',W),('pca',P)]:
            z=xx@w.T
            evaluate(z[:N],z[N:],f'{f}_{name}_{c}')
assert len(seen)==8 and len(allrows)==81
checked(Path(__file__))
(out/'sensitivity.json').write_text(json.dumps(dict(fits=allrows,sha256=files),allow_nan=False)+'\n')
