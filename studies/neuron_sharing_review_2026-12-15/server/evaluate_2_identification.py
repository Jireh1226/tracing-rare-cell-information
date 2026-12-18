# READ ONLY second pass: identification against every cell type, PCA with clipping, shrinkage, basis-free directions, 40-seed archive
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as AP
t0=time.time()
NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15'); relu=lambda v:np.maximum(v,0)
df=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=df.AuthorCellType.to_numpy(),df.donor_id.to_numpy()
def auc(p,n):
    r=rankdata(np.r_[p,n]); return float((r[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(n)))
def fitclf(z,y):
    sc=StandardScaler().fit(z); c=LogisticRegression(C=1.,max_iter=4000,tol=1e-7).fit(sc.transform(z),y); w=c.coef_[0]/sc.scale_; return w,float(c.intercept_[0]-w@sc.mean_)
out=dict(main=[],archive=[],expr=[])
rng=np.random.default_rng(1)
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text())
    X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); part=np.load(d/'partitions.npz'); mean_x=np.load(d/'training_reference_mean.npy').astype(float)
    tr,te,pr,va=[part[k] for k in ['train','test','probe','validation']]; cols=[np.array(man['panel_local'][k]) for k in ['cDC2','Pre-cDC']]; both=np.concatenate(cols)
    Xte,Xva,xp=X[te],X[va],X[pr].toarray(); lt,dt,lv=lab[te],don[te],lab[va]; yp=lab[pr]=='cDC2'
    sub=np.sort(np.random.default_rng(0).permutation(te)[:1500]); xs=X[sub].toarray()
    cnt=pd.Series(lt).value_counts(); types=[t for t in cnt.index if cnt[t]>=60 and t!='cDC2']
    grp={t:te[lt==t] for t in ['cDC2','Pre-cDC','CD14 Mono','CD16 Mono','cDC1'] if (lt==t).sum()>0}
    gx={t:X[r if len(r)<=1500 else np.sort(rng.permutation(r)[:1500])].toarray() for t,r in grp.items()}; gm={t:v.mean(0) for t,v in gx.items()}
    def ident(st,sv):
        rec=dict(); y=lt=='cDC2'; neg=np.sort(sv[lv!='cDC2'])[::-1]; k=len(neg)//100; cut=neg[k]; per=[]
        for v in man['test_donors']:
            m=dt==v; a=dict(donor=str(v),ap=float(AP(y[m],st[m])),ap_pre=float(AP(y[m&np.isin(lt,['cDC2','Pre-cDC'])],st[m&np.isin(lt,['cDC2','Pre-cDC'])])))
            a['auc']={t:(auc(st[m&y],st[m&(lt==t)]) if (m&(lt==t)).sum()>=10 else None) for t in types}; a['auc_all']=auc(st[m&y],st[m&~y])
            n=int((m&y).sum()); top=np.argsort(-st[m])[:n]; L=lt[m][top]; a['top']={t:int((L==t).sum()) for t in np.unique(L)}; a['n']=n
            a['miss']=int((st[m&y]<=cut).sum()); a['fp']=int((st[m&~y]>cut).sum()); a['nneg']=int((m&~y).sum()); per.append(a)
        rec['donors']=per; rec['cut_neg']=int(len(neg)); return rec
    w,b0=fitclf(xp,yp); e=ident(np.asarray(Xte@w).ravel()+b0,np.asarray(Xva@w).ravel()+b0); e['fold']=f; out['expr'].append(e)
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low','weighted']:
            rows=sam[a]; wt=sam['weights'] if a=='weighted' else np.ones(len(rows)); Xs=X[rows]; name=f'f{f}_s{s}_d8_{a}_relu'
            mu=Xs.T@wt/len(rows); cov=(Xs.T@Xs.multiply(wt[:,None]).tocsr()).toarray()/len(rows)-np.outer(mu,mu); _,Vp=eigh(cov,subset_by_index=[1992,1999])
            for model in ['hidden','original','pca','pca_clip']:
                if model in('hidden','original'):
                    par=np.load((NEW if model=='hidden' else OLD)/'fits'/name/'checkpoint_0100.npz'); W,b=par['W'].astype(float),par['b'].astype(float)
                    enc=(lambda v:relu(np.asarray(v@W.T))) if model=='hidden' else (lambda v:np.asarray(v@W.T)); dec=lambda h,c=slice(None):relu(h@W[:,c]+b[c])
                else:
                    W=Vp.T; b=mu-(mu@Vp)@Vp.T; enc=lambda v:np.asarray(v@Vp); dec=(lambda h,c=slice(None):h@W[:,c]+b[c]) if model=='pca' else (lambda h,c=slice(None):relu(h@W[:,c]+b[c]))
                r=dict(model=model,fold=f,seed=s,arm=a); r['mse_all']=float(np.square(dec(enc(xs))-xs).mean())
                if model!='pca_clip':
                    w,b0=fitclf(enc(xp),yp); r.update(ident(enc(Xte)@w+b0,enc(Xva)@w+b0))
                c=cols[0]; r['groups']={}
                G={t:(enc(v),v) for t,v in gx.items()}
                for t,(h,v) in G.items():
                    P=dec(h,c); D=gm[t][c]-mean_x[c]; r['groups'][t]=dict(bias=float((P-v[:,c]).mean()),gain=float(((P.mean(0)-mean_x[c])@D)/(D@D)),mse=float(np.square(P-v[:,c]).mean()),ref=float(np.square(mean_x[c]-v[:,c]).mean()),within=float(np.square(v[:,c]-v[:,c].mean(0)).mean()))
                r['contrast']={}
                for t in G:
                    if t=='cDC2': continue
                    for nm,cc in [('cDC2 panel',c),('all genes',slice(None))]:
                        D=gm['cDC2'][cc]-gm[t][cc]; Dh=dec(G['cDC2'][0],cc).mean(0)-dec(G[t][0],cc).mean(0); r['contrast'][t+'|'+nm]=float(D@Dh/(D@D))
                pool=[]; 
                for v in man['test_donors']:
                    ix=te[(dt==v)&np.isin(lt,['cDC2','Pre-cDC'])]; xx=X[ix].toarray(); pool.append(float(1-np.square(dec(enc(xx),both)-xx[:,both]).sum()/np.square(xx[:,both]-xx[:,both].mean(0)).sum()))
                r['pool_skill']=pool
                if model in('hidden','original'):
                    # basis-free: the single direction of latent space whose replacement by its mean costs each panel most
                    m=enc(Xs).mean(0); dirs={}
                    for nm,t,cc in [('cDC2','cDC2',cols[0]),('pre','Pre-cDC',cols[1]),('mono','CD14 Mono',cols[0])]:
                        h,v=G[t]; V=W[:,cc]; A=h-m; pre=h@V+b[cc]; y=v[:,cc]; base=np.square(relu(pre)-y).mean()
                        def dmg(U):  # U: k x 8 unit rows
                            p=A@U.T; return np.array([np.square(relu(pre-np.outer(p[:,j],U[j]@V))-y).mean()-base for j in range(len(U))])
                        U=rng.normal(size=(160,8)); U/=np.linalg.norm(U,axis=1,keepdims=True); U=np.r_[U,np.eye(8)]; val=dmg(U)
                        u=U[val.argmax()]; best=val.max(); step=.5
                        for it in range(40):
                            C=u+step*rng.normal(size=(24,8)); C/=np.linalg.norm(C,axis=1,keepdims=True); vv=dmg(C)
                            if vv.max()>best: best=vv.max(); u=C[vv.argmax()]
                            else: step*=.75
                        single=dmg(np.eye(8)); dirs[nm]=dict(u=u.tolist(),best=float(best),single=single.tolist(),ref=float(np.square(mean_x[cc]-y).mean()),top_axis=float(np.max(u**2)))
                    r['dirs']=dirs
                out['main'].append(r)
        print(f,s,round(time.time()-t0),'s',file=sys.stderr,flush=True)
    # the original forty-seed encoders at their selected checkpoints
    for p in sorted((OLD/'fits').glob(f'f{f}_s*_d8_*_relu')):
        q=p/'selected.npz'
        if not q.exists(): continue
        _,s,_,a,_=p.name.split('_'); W=np.load(q)['W'].astype(float); w,b0=fitclf(xp@W.T,yp); st=np.asarray(Xte@(W.T@w)).ravel()+b0; sv=np.asarray(Xva@(W.T@w)).ravel()+b0; e=ident(st,sv)
        out['archive'].append(dict(fold=f,seed=int(s[1:]),arm=a,ap=[x['ap'] for x in e['donors']],ap_pre=[x['ap_pre'] for x in e['donors']],mono=[x['auc'].get('CD14 Mono') for x in e['donors']],cd16=[x['auc'].get('CD16 Mono') for x in e['donors']],pre=[x['auc'].get('Pre-cDC') for x in e['donors']],miss=sum(x['miss'] for x in e['donors']),fp=sum(x['fp'] for x in e['donors'])))
    print('archive fold',f,len(out['archive']),round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
