# READ ONLY ninth pass: what the dendritic program shares its direction with, and what that does to other cells. Saved checkpoints only, nothing is trained.
# Expected before running, each of which can fail:
#   1. The dendritic and monocyte gene profiles overlap less across the 2,000 genes than inside the eight neurons, so compression adds overlap.
#   2. In CD14 monocytes the best linear readout gives more false dendritic signal than the model's ReLU output does.
#   3. That false signal in the linear readout rises with rarity and falls with weighting.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from sklearn.decomposition import FastICA
warnings.filterwarnings('ignore')
t0=time.time(); relu=lambda v:np.maximum(v,0)
OLD=Path('primary_resolution_2026-11-15'); K=20
lab=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False).AuthorCellType.to_numpy()
def unit(D): return D/np.linalg.norm(D,axis=0)
out=[]
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); parts=np.load(d/'partitions.npz'); te,tr=parts['test'],parts['train']
    sub=np.sort(np.random.default_rng(5+f).permutation(te)[:6000]); XA=X[sub].toarray(); n=len(XA); lt=lab[sub]
    T=X[np.sort(np.random.default_rng(50+f).permutation(tr)[:20000])].toarray(); m=T.mean(0); Z=T-m; C=Z.T@Z/len(Z); val,V=eigh(C,subset_by_index=[2000-30,1999]); val,V=val[::-1],V[:,::-1]
    ica=FastICA(n_components=K,whiten=False,random_state=0,max_iter=2000,tol=1e-5); S=ica.fit_transform(Z@V[:,:K]/np.sqrt(val[:K])); R=ica.components_.T; sd=S.std(0); sk=np.sign(((S/sd)**3).mean(0)); U=(V[:,:K]/np.sqrt(val[:K]))@R/sd*sk; A=(V[:,:K]*np.sqrt(val[:K]))@np.linalg.pinv(R).T*sd*sk
    Q=(XA-m)@U; raw=np.corrcoef(Q.T); Q=Q-Q.mean(0); e,E=np.linalg.eigh(Q.T@Q/n); G=E/np.sqrt(e)@E.T; F=Q@G; B=U@G; AG=A@np.linalg.inv(G); top=[]
    for k in range(K): t=pd.Series(F[:,k]).groupby(lt).agg(['mean','size']); top.append(t[t['size']>=20]['mean'].idxmax())
    c=top.index('cDC2'); y=F[:,c]; types=pd.Series(lt).value_counts(); types=types[types>=20].index.tolist(); masks={t:lt==t for t in types}
    by=lambda v:{t:float(v[q].mean()) for t,q in masks.items()}
    out.append(dict(model='programs',fold=f,top=top,dendritic=c,size={t:int(q.sum()) for t,q in masks.items()},gene_cos=(unit(A)[:,c]@unit(A)).tolist(),gene_cos_adjusted=(unit(AG)[:,c]@unit(AG)).tolist(),score_corr_before_decorrelation=raw[c].tolist(),score_corr=np.corrcoef(F.T)[c].tolist(),truth=by(y)))
    def fit(M):  # least-squares prediction of the dendritic score from the columns of M, with an intercept
        M1=np.c_[np.ones(n),M]; p=M1@np.linalg.lstsq(M1,y,rcond=None)[0]; return p,float(np.corrcoef(p,y)[0,1]**2)
    def record(model,s,a,W,b,H,Y):
        lin,r1=fit(H); own,r2=fit((Y@B)[:,[c]]); D=unit(W@A); DG=unit(W@AG)
        out.append(dict(model=model,fold=f,seed=s,arm=a,linear_r2=r1,own_r2=r2,cos=(D[:,c]@D).tolist(),cos_adjusted=(DG[:,c]@DG).tolist(),linear=by(lin),own=by(own)))
    for p in sorted((OLD/'fits').glob(f'f{f}_s*_d8_*_relu')):
        if not (p/'selected.npz').exists(): continue
        _,s,_,a,_=p.name.split('_'); z=np.load(p/'selected.npz'); W,b=z['W'].astype(float),z['b'].astype(float); H=XA@W.T; record('original',int(s[1:]),a,W,b,H,relu(H@W+b))
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low','weighted']:
            rows=sam[a]; wt=(sam['weights'] if a=='weighted' else np.ones(len(rows))).astype(float); wt=wt/wt.sum(); D=X[rows].toarray(); mu=wt@D; E_=(D-mu)*np.sqrt(wt)[:,None]; P=eigh(E_.T@E_,subset_by_index=[1992,1999])[1]; del D,E_
            H=(XA-mu)@P; record('pca',s,a,P.T,mu,H,relu(H@P.T+mu))
    print('fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
