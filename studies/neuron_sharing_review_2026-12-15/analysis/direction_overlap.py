from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, math, itertools
d=json.load(open(ROOT/'results/jarvis_eval2.json')); M=d['main']; ARMS=['high','low','weighted']
SG=np.array(list(itertools.product([1,-1],repeat=15)))
def flip(x): return float((np.abs(SG@x)>=abs(x.sum())-1e-12).mean())
def table(get,recs,label,nd=3):
    v={(r['fold'],r['seed'],r['arm']):get(r) for r in recs}; ks=sorted({k[:2] for k in v}); A=np.array([[v[k+(a,)] for a in ARMS] for k in ks]); m=A.mean(0); d1,d2=A[:,1]-A[:,0],A[:,2]-A[:,1]; fo=np.array([k[0] for k in ks])
    t=lambda x:x.mean()/(x.std(ddof=1)/math.sqrt(len(x)))
    print(f"{label:52s} "+' '.join(f'{x:.{nd}f}' for x in m)+f" | rar {d1.mean():+.{nd}f} up {int((d1>0).sum())}/15 t={t(d1):+.1f} p={flip(d1):.3f} folds "+' '.join(f'{d1[fo==f].mean():+.{nd}f}' for f in range(3))+f" | wt {d2.mean():+.{nd}f} dn {int((d2<0).sum())}/15 t={t(d2):+.1f} p={flip(d2):.3f} folds "+' '.join(f'{d2[fo==f].mean():+.{nd}f}' for f in range(3)))
    return A
def shares(x): x=np.maximum(np.array(x),0); return x/x.sum()
def S(r,a,b): return float(np.minimum(shares(r['dirs'][a]['single']),shares(r['dirs'][b]['single'])).sum())
def ov(r,a,b): u,v=np.array(r['dirs'][a]['u']),np.array(r['dirs'][b]['u']); return float((u@v)**2)
for m in ['hidden','original']:
    R=[r for r in M if r['model']==m]; print('=====',m)
    table(lambda r:S(r,'cDC2','pre'),R,'S cDC2 vs precursor panels (pooled donors)')
    table(lambda r:S(r,'cDC2','mono'),R,'S cDC2 vs CD14 mono, both on cDC2 panel')
    table(lambda r:ov(r,'cDC2','pre'),R,'basis-free: overlap of worst directions C,P')
    table(lambda r:ov(r,'cDC2','mono'),R,'basis-free: overlap of worst directions C,mono')
    table(lambda r:r['dirs']['cDC2']['best']/r['dirs']['cDC2']['ref'],R,'worst-direction damage / reference, cDC2')
    table(lambda r:max(r['dirs']['cDC2']['single'])/r['dirs']['cDC2']['ref'],R,'worst-neuron damage / reference, cDC2')
    table(lambda r:r['dirs']['cDC2']['top_axis'],R,'largest squared axis loading of worst direction')
    table(lambda r:max(r['dirs']['cDC2']['single'])/r['dirs']['cDC2']['best'],R,'worst neuron as share of worst direction')
# library size explanation
e=json.load(open(ROOT/'results/jarvis_eval.json')); print(type(e), list(e.keys())[:12] if isinstance(e,dict) else len(e))
def show(x,depth=0):
    if isinstance(x,dict):
        for k,v in list(x.items())[:14]: print('  '*depth+str(k),type(v).__name__,(len(v) if hasattr(v,'__len__') else v)); 
show(e)
