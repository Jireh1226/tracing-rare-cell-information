from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, itertools, math
from scipy import stats
d=json.load(open(ROOT/'results/jarvis_eval2.json'))
M=d['main']; ARMS=['high','low','weighted']
def flip(x):
    x=np.asarray(x,float); n=len(x); s=np.array(list(itertools.product([1,-1],repeat=n))) if n<=15 else np.random.default_rng(0).choice([1,-1],size=(100000,n)); v=s@x; return float((np.abs(v)>=abs(x.sum())-1e-12).mean())
def table(get,recs,label,nd=3):
    v={}
    for r in recs:
        q=get(r)
        if q is None: continue
        v[(r['fold'],r['seed'],r['arm'])]=q
    ks=sorted({k[:2] for k in v}); A=np.array([[v[k+(a,)] for a in ARMS] for k in ks]); m=A.mean(0); d1=A[:,1]-A[:,0]; d2=A[:,2]-A[:,1]; fo=np.array([k[0] for k in ks])
    f1=[d1[fo==f].mean() for f in range(3)]; f2=[d2[fo==f].mean() for f in range(3)]
    t=lambda x: x.mean()/(x.std(ddof=1)/math.sqrt(len(x)))
    p1=flip(d1) if len(d1)<=15 else stats.ttest_1samp(d1,0).pvalue; p2=flip(d2) if len(d2)<=15 else stats.ttest_1samp(d2,0).pvalue
    print(f"{label:44s} "+' '.join(f'{x:.{nd}f}' for x in m)+f" | rar {d1.mean():+.{nd}f} up {int((d1>0).sum())}/{len(d1)} t={t(d1):+.1f} p={p1:.4f} folds "+' '.join(f'{x:+.{nd}f}' for x in f1)+f" | wt {d2.mean():+.{nd}f} dn {int((d2<0).sum())}/{len(d2)} t={t(d2):+.1f} p={p2:.4f} folds "+' '.join(f'{x:+.{nd}f}' for x in f2))
    return A
H={m:[r for r in M if r['model']==m] for m in ['hidden','original','pca','pca_clip']}
print('== all-gene error'); 
T={m:table(lambda r:r['mse_all'],H[m],m+' mse all genes',5) for m in H}
for m in ['original','pca','pca_clip']: 
    x=T['hidden']/T[m]-1; print('hidden vs',m,'% diff by arm',(100*x.mean(0)).round(2),'hidden better in',int((x<0).sum()),'of',x.size)
print('== identification')
for m in ['hidden','original','pca']:
    table(lambda r:np.mean([x['ap'] for x in r['donors']]),H[m],m+' AP cDC2 vs all')
    table(lambda r:np.mean([x['ap_pre'] for x in r['donors']]),H[m],m+' AP cDC2 vs precursors')
    table(lambda r:np.mean([x['auc_all'] for x in r['donors']]),H[m],m+' AUROC vs all',4)
    table(lambda r:sum(x['miss'] for x in r['donors'])/sum(x['n'] for x in r['donors']),H[m],m+' missed share at 1% all-type cut')
    table(lambda r:sum(x['fp'] for x in r['donors'])/sum(x['nneg'] for x in r['donors']),H[m],m+' test false pos rate',4)
    types=sorted({t for r in H[m] for x in r['donors'] for t in x['auc']})
    for t in types:
        if all(all(x['auc'].get(t) is not None for x in r['donors'])==False for r in H[m]): 
            pass
        def g(r): 
            q=[x['auc'][t] for x in r['donors'] if x['auc'].get(t) is not None]; return np.mean(q) if q else None
        try: 
            if m=='hidden': table(g,H[m],'   AUROC vs '+t,4)
        except KeyError as e: print('   missing somewhere',t)
    # who sits in the top n
    for a in ARMS:
        c={}; n=0
        for r in H[m]:
            if r['arm']!=a: continue
            for x in r['donors']:
                n+=x['n']
                for t,k in x['top'].items(): c[t]=c.get(t,0)+k
        print('   top-n composition',m,a,{t:round(k/n,3) for t,k in sorted(c.items(),key=lambda z:-z[1])[:7]})
print('expr',[ (e['fold'],[round(x['ap'],3) for x in e['donors']],[round(x['ap_pre'],3) for x in e['donors']],sum(x['miss'] for x in e['donors']),sum(x['n'] for x in e['donors'])) for e in d['expr']])
