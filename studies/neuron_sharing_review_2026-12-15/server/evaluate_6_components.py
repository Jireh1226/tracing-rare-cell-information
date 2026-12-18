# READ ONLY sixth pass: how many uncorrelated expression patterns do the eight-neuron models carry? Any linear readout of eight numbers can total at most 8.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json, time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
t0=time.time(); relu=lambda v:np.maximum(v,0)
NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15'); K=200
def corr2(A,F):
    A=A-A.mean(0); s=np.linalg.norm(A,axis=0); return np.square((A*F).sum(0)/np.where(s>1e-12,s,np.inf))      # F has unit-norm, mean-zero columns
def linear(H,F):
    Q=np.linalg.qr(np.c_[np.ones(len(H)),H])[0][:,1:]; return np.square(Q.T@F).sum(0)
out=[]
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); te=np.load(d/'partitions.npz')['test']
    rng=np.random.default_rng(5+f); sub=np.sort(rng.permutation(te)[:6000]); XA=X[sub].toarray(); Z=XA-XA.mean(0); val,V=eigh(Z.T@Z,subset_by_index=[2000-K,1999]); val,V=val[::-1],V[:,::-1]; F=Z@V/np.sqrt(val)
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low','weighted']:
            rows=sam[a]; wt=(sam['weights'] if a=='weighted' else np.ones(len(rows))).astype(float); wt=wt/wt.sum(); D=X[rows].toarray(); mu=wt@D; E=(D-mu)*np.sqrt(wt)[:,None]; P8=eigh(E.T@E,subset_by_index=[1992,1999])[1]; del D,E
            S=(XA-mu)@P8; out.append(dict(model='pca',fold=f,seed=s,arm=a,own=corr2(S@P8.T@V,F).tolist(),floored=corr2(relu(S@P8.T+mu)@V,F).tolist(),linear=linear(S,F).tolist()))
            for model in ['hidden','original']:
                p=np.load((NEW if model=='hidden' else OLD)/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz'); W,b=p['W'].astype(float),p['b'].astype(float); act=relu if model=='hidden' else (lambda v:v); H=act(XA@W.T); Y=H@W+b
                B=np.linalg.lstsq(np.c_[np.ones(len(S)),S],H,rcond=None)[0]; r=H-np.c_[np.ones(len(S)),S]@B
                out.append(dict(model=model,fold=f,seed=s,arm=a,own=corr2(relu(Y)@V,F).tolist(),before_relu=corr2(Y@V,F).tolist(),linear=linear(H,F).tolist(),activations_from_pca=(1-np.square(r).sum(0)/np.square(H-H.mean(0)).sum(0)).tolist(),outputs_at_zero=float((Y<=0).mean()),true_zeros=float((XA==0).mean()),zero_hit=float((Y<=0)[XA==0].mean()),zero_miss=float((Y<=0)[XA>0].mean())))
        print(f,s,round(time.time()-t0),'s',file=sys.stderr,flush=True)
    out.append(dict(model='spectrum',fold=f,share=(val/np.square(Z).sum()).tolist()))
json.dump(out,sys.stdout)
