"""From the Jarvis project root. Models and classifier are fixed during interventions."""
import os, sys, json, hashlib
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='2'
import numpy as np, pandas as pd, sklearn
from scipy import sparse
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.preprocessing import StandardScaler
out=Path(__file__).resolve().parent
old=Path('primary_resolution_2026-11-15')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def overlap(x,y):
    x,y=np.maximum(0,x),np.maximum(0,y)
    if x.sum()==0 or y.sum()==0: return None,None
    u,v=x/x.sum(),y/y.sum()
    return float(np.minimum(u,v).sum()),float(np.minimum.outer(u,v).sum()/len(u))
def probe(z,y):
    scale=StandardScaler().fit(z)
    r=LogisticRegression(C=1.,max_iter=4000,tol=1e-7,solver='lbfgs').fit(scale.transform(z),y)
    assert r.n_iter_.max()<4000
    return lambda v:r.decision_function(scale.transform(v))
def decisions(clf,t,v):
    scores=clf(t)
    # Largest attainable set of positives under a 1% validation FPR limit.
    negatives=np.sort(clf(v))[::-1]
    allowed=len(negatives)//100
    boundary=negatives[allowed]
    assert (negatives>boundary).sum()<=allowed
    return [dict(miss=int(np.sum(pos[m]&(scores[m]<=boundary))),
                 fp=int(np.sum(~pos[m]&(scores[m]>boundary))),
                 cutoff=float(boundary),vn=len(negatives),vfp=int((negatives>boundary).sum())) for m in masks]
def baseline(p,y,t,mask):
    clf=probe(p,y)
    return [float(ap(pos[m],clf(t[m]))) for m in mask]
def score(group,x,h,w,b,mean_x,mean_h,which,cols):
    y=x[which][:,cols]
    pre=h[which]@w[:,cols]+b[cols]
    base=np.square(np.maximum(pre,0)-y).mean()
    ref=np.square(mean_x[cols]-y).mean()
    result=dict(intact=base,ref=ref,n=len(y),rates=(h[which]>0).mean(0).tolist())
    for what,anchor in [('mean',mean_h),('zero',mean_h*0)]:
        changes=[]
        for k in range(8):
            altered=pre+(anchor[k]-h[which,k,None])*w[k,cols]
            damage=np.square(np.maximum(altered,0)-y).mean()-base
            changes.append(damage)
        result[what]=np.array(changes).tolist()
    return result
def run_one(mdl,ztrain,zp,zt,zv,w,b,meta):
    avg=ztrain.mean(axis=0)
    r=probe(zp,py)
    test_calls=decisions(r,zt,zv)
    for d,msk in enumerate(masks):
        y=pos[msk]
        h=zt[msk]
        x=test[msk]
        a,p=[score(j,x,h,w,b,mean_x,avg,which,cols) for j,(which,cols) in enumerate(zip((y,~y),panels))]
        rec=dict(**meta,model=mdl,donor=(f*3+d if f<2 else 5+d),target=a,precursor=p,
                 ap=float(ap(y,r(h))),expression=full[d],pca=pca[d],prevalence=y.mean())
        rec.update(calls=test_calls[d],full_calls=full_calls[d],pca_calls=pca_calls[d])
        for key in ('mean','zero'):
            rec[key],rec[key+'_random']=overlap(a[key],p[key])
        pair=np.array(a['rates']),np.array(p['rates'])
        if mdl=='hidden':
            rec.update(coactive=pair[0]@pair[1],random_on=pair[0].sum()*pair[1].sum()/8,
                       on_c=pair[0].sum(),on_p=pair[1].sum(),dead=int((ztrain.max(0)==0).sum()),
                       always=int((ztrain.min(0)>0).sum()))
        rec['lost_AP']=[]
        for k in range(8):
            mod=h.copy()
            mod[:,k]=avg[k]
            rec['lost_AP'].append(float(rec['ap']-ap(y,r(mod))))
        records.append(rec)
lock=json.loads((old/'LOCK.json').read_text())
raw=Path('data/raw/hca_observations.csv.gz')
assert sha(raw)==lock['hashes'][str(raw)]
df=pd.read_csv(raw,index_col=0,low_memory=False)
lab,donor=df.AuthorCellType.to_numpy(),df.donor_id.to_numpy()
assert (lab=='cDC2').sum()==2580
records=[]
seen=set()
for f in range(3):
    path=Path('data/processed')/f'fold_{f}'
    for name in ('manifest.json','expression_log1p.npz','partitions.npz','training_reference_mean.npy'):
        assert sha(path/name)==lock['hashes'][str(path/name)]
    manifest=json.loads((path/'manifest.json').read_text())
    X=sparse.load_npz(path/'expression_log1p.npz').astype(np.float64)
    part=np.load(path/'partitions.npz')
    mean_x=np.load(path/'training_reference_mean.npy').astype(float)
    train=part['train']
    idx=part['test']
    assert not set(donor[idx])&(seen|set(donor[train])|set(donor[part['validation']])|set(donor[part['probe']]))
    seen.update(donor[idx])
    idx=idx[np.isin(lab[idx],['cDC2','Pre-cDC'])]
    pos=lab[idx]=='cDC2'
    test=X[idx].toarray()
    masks=[donor[idx]==v for v in manifest['test_donors']]
    assert np.sum(masks,0).min()==np.sum(masks,0).max()==1
    pi=part['probe']
    xp=X[pi].toarray()
    py=lab[pi]=='cDC2'
    assert py.sum()==100 and len(pi)==500
    panels=[manifest['panel_local'][k] for k in ['cDC2','Pre-cDC']]
    assert len(set(panels[0]+panels[1]))==40
    vid=part['validation']
    valid=X[vid[lab[vid]=='Pre-cDC']].toarray()
    assert len(valid)>0
    full=baseline(xp,py,test,masks)
    full_calls=decisions(probe(xp,py),test,valid)
    for s in range(10000,10005):
        sam=old/'samples'/f'f{f}_s{s}.npz'
        sample=np.load(sam)
        assert np.array_equal(sample['low'],sample['weighted'])
        for arm in ('high','low','weighted'):
            name=f'f{f}_s{s}_d8_{arm}_relu'
            rows=sample[arm]
            weights=sample['weights'] if arm=='weighted' else np.ones(len(rows))
            rare=lab[rows]=='cDC2'
            assert rare.sum()==(1000 if arm=='high' else 100)
            assert np.isclose(weights[rare].sum()/len(rows),.005 if arm=='low' else .05)
            assert np.isclose(weights.mean(),1)
            xx=X[rows]
            mu=xx.T@weights/len(rows)
            cov=(xx.T@xx.multiply(weights[:,None])).toarray()/len(rows)-np.outer(mu,mu)
            eig,v=eigh(cov,subset_by_index=[1992,1999],check_finite=True)
            pca=baseline(xp@v,py,test@v,masks)
            pca_calls=decisions(probe(xp@v,py),test@v,valid@v)
            assert np.linalg.norm(cov@v-v*eig)<1e-7
            rc=json.loads((out/'fits'/name/'receipt.json').read_text())
            assert rc['sample_sha']==sha(sam) and rc['design']==sha(out/'design.md') and rc['source']==sha(out/'fit.py')
            for mdl,folder in [('hidden',out),('original',old)]:
                checkpoints=(100,25,50) if mdl=='hidden' else (100,)
                for ep in checkpoints:
                    file=folder/'fits'/name/f'checkpoint_{ep:04d}.npz'
                    digest=sha(file)
                    if mdl=='hidden': assert digest==rc['metrics'][str(ep)]['sha']
                    params=np.load(file)
                    w,b=params['W'].astype(float),params['b'].astype(float)
                    def h(v):
                        z=v@w.T
                        return np.maximum(z,0) if mdl=='hidden' else z
                    run_one(mdl,h(xx),h(xp),h(test),h(valid),w,b,dict(arm=arm,fold=f,seed=s,epoch=ep,fit=digest,sample=rc['sample_sha']))
        print(f,s,len(records),flush=True)
assert len(seen)==8 and len(records)==480
(out/'observed.json').write_text(json.dumps(dict(rows=records,script=sha(Path(__file__)),design=sha(out/'design.md'),numpy=np.__version__,sklearn=sklearn.__version__),allow_nan=False))
