# READ ONLY third pass: is the identification cost real for stronger classifiers and for neighbours, and which unit carries it
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as AP
t0=time.time()
NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15'); relu=lambda v:np.maximum(v,0)
df=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=df.AuthorCellType.to_numpy(),df.donor_id.to_numpy()
def auc(p,n):
    r=rankdata(np.r_[p,n]); return float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n)))
out=dict(main=[],archive=[],expr=[])
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text())
    X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); part=np.load(d/'partitions.npz'); tr,te,pr=part['train'],part['test'],part['probe']
    fit=np.sort(np.r_[tr,pr]); lf,lt,dt=lab[fit],lab[te],don[te]; yf=lf=='cDC2'; yt=lt=='cDC2'; donors=list(man['test_donors']); Xf,Xt=X[fit],X[te]; pin=np.isin(fit,pr)
    assert not set(don[fit])&set(don[te])
    def score(s):
        a=[]
        for v in donors:
            m=dt==v; q=m&np.isin(lt,['cDC2','Pre-cDC']); n=int((m&yt).sum()); top=lt[m][np.argsort(-s[m])[:n]]
            a.append(dict(ap=float(AP(yt[m],s[m])),ap_pre=float(AP(yt[q],s[q])),mono=auc(s[m&yt],s[m&(lt=='CD14 Mono')]),pre=auc(s[m&yt],s[m&(lt=='Pre-cDC')]),top=float((top=='cDC2').mean()),top_mono=float((top=='CD14 Mono').mean())))
        return a
    def lr(z,y):
        sc=StandardScaler().fit(z); c=LogisticRegression(C=1.,max_iter=4000,tol=1e-7).fit(sc.transform(z),y); w=c.coef_[0]/sc.scale_; return w,float(c.intercept_[0]-w@sc.mean_)
    def full(zf,zt,boost,neigh):
        r={}; w,b=lr(zf[pin],yf[pin]); r['lr500']=score(zt@w+b); w,b=lr(zf,yf); r['lrall']=score(zt@w+b)
        if boost:
            g=HistGradientBoostingClassifier(max_iter=150,learning_rate=.1,early_stopping=False,random_state=0).fit(zf,yf); r['hgb']=score(g.predict_proba(zt)[:,1])
            g=HistGradientBoostingClassifier(max_iter=60,learning_rate=.1,early_stopping=False,random_state=0).fit(zf[pin],yf[pin]); r['hgb500']=score(g.predict_proba(zt)[:,1])
        if neigh:
            q=[]
            for v in donors:
                m=dt==v; Z=zt[m]; L=lt[m]; _,ix=cKDTree(Z).query(Z[L=='cDC2'],k=16); N=L[ix[:,1:]]; q.append(dict(own=float((N=='cDC2').mean()),mono=float((N=='CD14 Mono').mean()),pre=float((N=='Pre-cDC').mean()),major=float(((N=='cDC2').mean(1)>.5).mean()),mono_major=float(((N=='CD14 Mono').mean(1)>.5).mean())))
            r['nn']=q
        r['gap']={}
        for t in ['CD14 Mono','Pre-cDC','rest']:
            gt=(lf==t) if t!='rest' else ~yf; tt=(lt==t) if t!='rest' else ~yt
            a,b=zf[yf],zf[gt]; B=np.r_[a,b]; sd=B.std(0); sd[sd==0]=np.inf; g=(a.mean(0)-b.mean(0))/sd; k=int(np.abs(g).argmax()); s=np.sign(g[k])
            C=((len(a)-1)*np.cov(a.T)+(len(b)-1)*np.cov(b.T))/(len(B)-2); u=np.linalg.solve(C+1e-9*np.trace(C)/8*np.eye(8),a.mean(0)-b.mean(0)); per=[]; fis=[]; allu=[]
            for v in donors:
                m=dt==v; x,y=zt[m&yt],zt[m&tt]; per.append(float(s*(x[:,k].mean()-y[:,k].mean())/sd[k])); px,py=x@u,y@u; fis.append(float((px.mean()-py.mean())/np.sqrt((px.var()*len(px)+py.var()*len(py))/(len(px)+len(py))))); allu.append(((x.mean(0)-y.mean(0))/sd).tolist())
            r['gap'][t]=dict(unit=k,train=float(abs(g[k])),test=per,fisher=fis,units=np.mean(allu,0).tolist(),train_units=g.tolist())
        return r
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low','weighted']:
            rows=sam[a]; wt=sam['weights'] if a=='weighted' else np.ones(len(rows)); Xs=X[rows]; name=f'f{f}_s{s}_d8_{a}_relu'
            for model in ['hidden','original','pca']:
                if model=='pca':
                    mu=Xs.T@wt/len(rows); cov=(Xs.T@Xs.multiply(wt[:,None]).tocsr()).toarray()/len(rows)-np.outer(mu,mu); _,V=eigh(cov,subset_by_index=[1992,1999]); enc=lambda v:np.asarray(v@V)
                else:
                    W=np.load((NEW if model=='hidden' else OLD)/'fits'/name/'checkpoint_0100.npz')['W'].astype(float); enc=(lambda v:relu(np.asarray(v@W.T))) if model=='hidden' else (lambda v:np.asarray(v@W.T))
                zf,zt=enc(Xf),enc(Xt); r=dict(model=model,fold=f,seed=s,arm=a); r.update(full(zf,zt,True,True)); m=enc(Xs).mean(0); c=zt[yt].mean(0)-m
                r['cos']={t:float(c@(zt[lt==t].mean(0)-m)/(np.linalg.norm(c)*np.linalg.norm(zt[lt==t].mean(0)-m))) for t in ['CD14 Mono','CD16 Mono','cDC1','Pre-cDC']}
                r['dist']={t:float(np.linalg.norm(zt[yt].mean(0)-zt[lt==t].mean(0))/np.linalg.norm(c)) for t in ['CD14 Mono','CD16 Mono','cDC1','Pre-cDC']}
                if model=='hidden':
                    w,b=lr(zf[pin],yf[pin]); base=np.mean([x['ap'] for x in score(zt@w+b)]); r['unit_ap_drop']=[float(base-np.mean([x['ap'] for x in score(zt@w+b+(m[k]-zt[:,k])*w[k])])) for k in range(8)]
                out['main'].append(r)
        print(f,s,round(time.time()-t0),'s',file=sys.stderr,flush=True)
    for p in sorted((OLD/'fits').glob(f'f{f}_s*_d8_*_relu')):
        q=p/'selected.npz'
        if not q.exists(): continue
        _,s,_,a,_=p.name.split('_'); W=np.load(q)['W'].astype(float); s=int(s[1:]); r=dict(fold=f,seed=s,arm=a); r.update(full(np.asarray(Xf@W.T),np.asarray(Xt@W.T),s<10010,True)); out['archive'].append(r)
    print('archive',f,len(out['archive']),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    sc=StandardScaler(with_mean=False).fit(Xf); c=LogisticRegression(C=.01,max_iter=500).fit(sc.transform(Xf),yf); out['expr'].append(dict(fold=f,lrall=score(c.decision_function(sc.transform(Xt))),iters=int(c.n_iter_[0]))); print('expr',f,round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
