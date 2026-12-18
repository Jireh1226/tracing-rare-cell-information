# READ ONLY eighth pass: the five-seed program result on all forty original seeds (selected checkpoints). Predictions were written first, in PREDICTIONS_35_seeds.md.
# Also: the same logistic classifier on the model's ReLU output instead of its eight activations, and a flexible regressor on PCA's eight scores.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from scipy.spatial import cKDTree
from sklearn.decomposition import FastICA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP
warnings.filterwarnings('ignore')
t0=time.time(); relu=lambda v:np.maximum(v,0)
NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15'); K=20
obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab=obs.AuthorCellType.to_numpy(); don=obs.donor_id.to_numpy()
def corr2(A,F): A=A-A.mean(0); s=np.linalg.norm(A,axis=0); return np.square((A*F).sum(0)/np.where(s>1e-12,s,np.inf))
def linear(H,F): Q=np.linalg.qr(np.c_[np.ones(len(H)),H])[0][:,1:]; return np.square(Q.T@F).sum(0)
out=[]
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); parts=np.load(d/'partitions.npz'); te,tr,pr=parts['test'],parts['train'],parts['probe']
    sub=np.sort(np.random.default_rng(5+f).permutation(te)[:6000]); XA=X[sub].toarray(); n=len(XA)
    T=X[np.sort(np.random.default_rng(50+f).permutation(tr)[:20000])].toarray(); m=T.mean(0); Z=T-m; C=Z.T@Z/len(Z); val,V=eigh(C,subset_by_index=[2000-30,1999]); val,V=val[::-1],V[:,::-1]
    ica=FastICA(n_components=K,whiten=False,random_state=0,max_iter=2000,tol=1e-5); S=ica.fit_transform(Z@V[:,:K]/np.sqrt(val[:K])); R=ica.components_.T; sd=S.std(0); sk=np.sign(((S/sd)**3).mean(0)); U=(V[:,:K]/np.sqrt(val[:K]))@R/sd*sk; A=(V[:,:K]*np.sqrt(val[:K]))@np.linalg.pinv(R).T*sd*sk
    Q=(XA-m)@U; Q=Q-Q.mean(0); e,E=np.linalg.eigh(Q.T@Q/n); G=E/np.sqrt(e)@E.T; F=Q@G/np.sqrt(n); B=U@G; target=Z@B; top=[]
    for k in range(K): t=pd.Series(F[:,k]).groupby(lab[sub]).agg(['mean','size']); top.append(t[t['size']>=20]['mean'].idxmax())
    out.append(dict(model='programs',fold=f,top=top)); iu=np.triu_indices(K,1)
    X5=X[pr].toarray(); y5=lab[pr]=='cDC2'; XT=X[te].toarray().astype(np.float32); lt,dt=lab[te],don[te]; yt=lt=='cDC2'; donors=list(man['test_donors'])
    def ap(z5,zt):
        mu5,s5=z5.mean(0),z5.std(0); s5=np.where(s5>1e-9,s5,np.inf); c=LogisticRegression(C=1.,max_iter=4000,tol=1e-6).fit((z5-mu5)/s5,y5); w=c.coef_[0]/s5; s=zt@w.astype(zt.dtype); q=np.isin(lt,['cDC2','Pre-cDC'])
        return dict(all=[float(AP(yt[dt==v],s[dt==v])) for v in donors],pre=[float(AP(yt[(dt==v)&q],s[(dt==v)&q])) for v in donors])
    out.append(dict(model='genes',fold=f,ap=ap(X5,XT)))
    def record(model,s,a,W,b,act,knn):
        H=act(XA@W.T); h5=act(X5@W.T); hT=act(XT@W.T.astype(np.float32)); D=W@A; D=D/np.linalg.norm(D,axis=0); r=dict(model=model,fold=f,seed=s,arm=a,own=corr2(relu(H@W+b)@B,F).tolist(),linear=linear(H,F).tolist(),cos=(D.T@D)[iu].tolist(),ap_activations=ap(h5,hT),ap_output=ap(relu(h5@W+b),relu(hT@W.astype(np.float32)+b.astype(np.float32))))
        if knn: r['knn']=corr2(target[cKDTree(act(T@W.T)).query(H,k=20,workers=6)[1]].mean(1),F).tolist()
        out.append(r)
    for p in sorted((OLD/'fits').glob(f'f{f}_s*_d8_*_relu')):
        if not (p/'selected.npz').exists(): continue
        _,s,_,a,_=p.name.split('_'); s=int(s[1:]); z=np.load(p/'selected.npz'); record('original',s,a,z['W'].astype(float),z['b'].astype(float),lambda v:v,s<10005)
    print('forty seeds, fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low','weighted']:
            z=np.load(NEW/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz'); record('hidden',s,a,z['W'].astype(float),z['b'].astype(float),relu,True)
            rows=sam[a]; wt=(sam['weights'] if a=='weighted' else np.ones(len(rows))).astype(float); wt=wt/wt.sum(); D=X[rows].toarray(); mu=wt@D; E_=(D-mu)*np.sqrt(wt)[:,None]; P=eigh(E_.T@E_,subset_by_index=[1992,1999])[1]; del D,E_
            H=(XA-mu)@P; h5=(X5-mu)@P; hT=(XT-mu.astype(np.float32))@P.astype(np.float32); y=H@P.T+mu
            out.append(dict(model='pca',fold=f,seed=s,arm=a,own=corr2(y@B,F).tolist(),floored=corr2(relu(y)@B,F).tolist(),linear=linear(H,F).tolist(),knn=corr2(target[cKDTree((T-mu)@P).query(H,k=20,workers=6)[1]].mean(1),F).tolist(),ap_activations=ap(h5,hT),ap_output=ap(relu(h5@P.T+mu),relu(hT@P.T.astype(np.float32)+mu.astype(np.float32)))))
        print(f,s,round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
