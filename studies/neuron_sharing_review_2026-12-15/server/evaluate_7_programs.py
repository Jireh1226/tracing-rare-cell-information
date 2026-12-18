# READ ONLY seventh pass: gene programs found by independent component analysis on training donors, without using any network. How many does each eight-number model give back on unseen donors?
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from sklearn.decomposition import FastICA
t0=time.time(); relu=lambda v:np.maximum(v,0)
NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15'); KS=[12,20,30]
lab=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False).AuthorCellType.to_numpy()
def corr2(A,F): A=A-A.mean(0); s=np.linalg.norm(A,axis=0); return np.square((A*F).sum(0)/np.where(s>1e-12,s,np.inf))
def linear(H,F): Q=np.linalg.qr(np.c_[np.ones(len(H)),H])[0][:,1:]; return np.square(Q.T@F).sum(0)
def cosines(D): D=D/np.maximum(np.linalg.norm(D,axis=0),1e-12); return D.T@D
out=[]
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); parts=np.load(d/'partitions.npz'); te,tr=parts['test'],parts['train']; both=np.array(man['panel_local']['cDC2'])
    rng=np.random.default_rng(5+f); sub=np.sort(rng.permutation(te)[:6000]); XA=X[sub].toarray(); n=len(XA); lt=lab[sub]
    T=X[np.sort(np.random.default_rng(50+f).permutation(tr)[:20000])].toarray(); m=T.mean(0); Z=T-m; C=Z.T@Z/len(Z); val,V=eigh(C,subset_by_index=[2000-max(KS),1999]); val,V=val[::-1],V[:,::-1]; prog={}
    for K in KS:
        P=Z@V[:,:K]/np.sqrt(val[:K])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); ica=FastICA(n_components=K,whiten=False,random_state=0,max_iter=2000,tol=1e-5); S=ica.fit_transform(P); warn=len(w)
        R=ica.components_.T; sd=S.std(0); sk=np.sign(((S/sd)**3).mean(0)); U=(V[:,:K]/np.sqrt(val[:K]))@R/sd*sk; A=(V[:,:K]*np.sqrt(val[:K]))@np.linalg.pinv(R).T*sd*sk
        Q=(XA-m)@U; c=Q.mean(0); Q=Q-c; e,E=np.linalg.eigh(Q.T@Q/n); G=E/np.sqrt(e)@E.T; F=Q@G/np.sqrt(n); B=U@G; g=F*np.sqrt(n)
        info=[]
        for k in range(K):
            t=pd.Series(g[:,k]).groupby(lt).agg(['mean','size']); t=t[t['size']>=20].sort_values('mean',ascending=False); info.append(dict(top=[[i,round(float(r['mean']),2),int(r['size'])] for i,r in t.head(3).iterrows()],kurtosis=float((g[:,k]**4).mean()-3),share_on=float((g[:,k]>2).mean()),genes=[man['genes'][j] if 'genes' in man else int(j) for j in np.argsort(-A[:,k])[:8]]))
        prog[K]=(B,F,A,info); out.append(dict(model='programs',fold=f,K=K,info=info,ica_warnings=warn,iterations=int(ica.n_iter_),variance=float(val[:K].sum()/np.trace(C))))
    del T,Z
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low','weighted']:
            rows=sam[a]; wt=(sam['weights'] if a=='weighted' else np.ones(len(rows))).astype(float); wt=wt/wt.sum(); D=X[rows].toarray(); mu=wt@D; E_=(D-mu)*np.sqrt(wt)[:,None]; P8=eigh(E_.T@E_,subset_by_index=[1992,1999])[1]; del D,E_
            S8=(XA-mu)@P8; pr=S8@P8.T+mu
            out.append(dict(model='pca',fold=f,seed=s,arm=a,**{str(K):dict(own=corr2(pr@prog[K][0],prog[K][1]).tolist(),floored=corr2(relu(pr)@prog[K][0],prog[K][1]).tolist(),linear=linear(S8,prog[K][1]).tolist()) for K in KS}))
            for model in ['hidden','original']:
                p=np.load((NEW if model=='hidden' else OLD)/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz'); W,b=p['W'].astype(float),p['b'].astype(float); act=relu if model=='hidden' else (lambda v:v); H=act(XA@W.T); Y=relu(H@W+b)
                out.append(dict(model=model,fold=f,seed=s,arm=a,**{str(K):dict(own=corr2(Y@prog[K][0],prog[K][1]).tolist(),linear=linear(H,prog[K][1]).tolist(),cos=cosines(W@prog[K][2])[np.triu_indices(K,1)].tolist()) for K in KS}))
        print(f,s,round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
