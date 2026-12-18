# READ ONLY fifth pass: are the gene directions (columns of W) the ones PCA would give, and do genes share a direction because they vary together?
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json, time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
t0=time.time(); relu=lambda v:np.maximum(v,0)
NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15')
def unit(M): return M/np.maximum(np.linalg.norm(M,axis=0),1e-12)
def pairs(W,V,R,g):
    i,j=np.triu_indices(len(g),1); A=unit(W[:,g]); B=unit(V.T[:,g]); c=(A.T@A)[i,j]; p=(B.T@B)[i,j]; r=R[np.ix_(g,g)][i,j]; hi=c>.7; un=np.abs(r)<.02; lo=c<-.5
    return dict(genes=len(g),cos_vs_pca=float(np.corrcoef(c,p)[0,1]),cos_vs_corr=float(np.corrcoef(c,r)[0,1]),pca_vs_corr=float(np.corrcoef(p,r)[0,1]),rms_cos=float(np.sqrt(np.mean(c*c))),
        strong_pairs=int(hi.sum()),strong_mean_corr=float(r[hi].mean()) if hi.any() else None,strong_share_positive=float((r[hi]>0).mean()) if hi.any() else None,strong_share_above_01=float((r[hi]>.1).mean()) if hi.any() else None,
        all_mean_corr=float(r.mean()),all_share_above_01=float((r>.1).mean()),opposite_pairs=int(lo.sum()),opposite_mean_corr=float(r[lo].mean()) if lo.any() else None,
        unrelated_pairs=int(un.sum()),unrelated_rms_cos=float(np.sqrt(np.mean(c[un]**2))) if un.any() else None,unrelated_share_strong=float((np.abs(c[un])>.7).mean()) if un.any() else None)
out=[]
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); te=np.load(d/'partitions.npz')['test']; both=np.concatenate([np.array(man['panel_local'][k]) for k in ['cDC2','Pre-cDC']])
    rng=np.random.default_rng(5+f); sub=np.sort(rng.permutation(te)[:6000]); XA=X[sub].toarray(); vA=XA.var(0)
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low','weighted']:
            rows=sam[a]; wt=(sam['weights'] if a=='weighted' else np.ones(len(rows))).astype(float); wt=wt/wt.sum(); D=X[rows].toarray(); mu=wt@D; E=(D-mu)*np.sqrt(wt)[:,None]; C=E.T@E; del D,E
            sd=np.sqrt(np.maximum(np.diag(C),1e-12)); R=C/np.outer(sd,sd); val,V=eigh(C,subset_by_index=[1992,1999]); best=val.sum(); S9=np.linalg.qr(np.c_[mu,V])[0]
            U=eigh(C+np.outer(mu,mu),subset_by_index=[1992,1999])[1]
            for model in ['hidden','original']:
                p=np.load((NEW if model=='hidden' else OLD)/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz'); W,b=p['W'].astype(float),p['b'].astype(float); act=relu if model=='hidden' else (lambda v:v)
                Q=np.linalg.qr(W.T)[0]; net=1-np.square(relu(act(XA@W.T)@W+b)-XA).mean(0)/np.where(vA>0,vA,np.inf); g=np.where((net>=.5)&(vA>0))[0]
                out.append(dict(model=model,fold=f,seed=s,arm=a,same_space_pca=float(np.square(Q.T@V).sum()/8),same_space_pca_uncentred=float(np.square(Q.T@U).sum()/8),inside_pca_plus_mean=float(np.square(Q.T@S9).sum()/8),
                    variance_vs_pca=float(np.trace(Q.T@C@Q)/best),pca_share_of_variance=float(best/np.trace(C)),recovered=pairs(W,V,R,g),markers=pairs(W,V,R,both)))
        print(f,s,round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
