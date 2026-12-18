from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, math, itertools
d=json.load(open(ROOT/'results/jarvis_eval2.json')); M=d['main']; ARMS=['high','low','weighted']
SG=np.array(list(itertools.product([1,-1],repeat=15)))
def flip(x): return float((np.abs(SG@x)>=abs(x.sum())-1e-12).mean())
def table(get,recs,label,nd=3):
    v={(r['fold'],r['seed'],r['arm']):get(r) for r in recs}; ks=sorted({k[:2] for k in v}); A=np.array([[v[k+(a,)] for a in ARMS] for k in ks]); m=A.mean(0); d1,d2=A[:,1]-A[:,0],A[:,2]-A[:,1]; fo=np.array([k[0] for k in ks])
    t=lambda x:x.mean()/(x.std(ddof=1)/math.sqrt(len(x)))
    print(f"{label:46s} "+' '.join(f'{x:.{nd}f}' for x in m)+f" | rar {d1.mean():+.{nd}f} up {int((d1>0).sum())}/15 t={t(d1):+.1f} p={flip(d1):.4f} folds "+' '.join(f'{d1[fo==f].mean():+.{nd}f}' for f in range(3))+f" | wt {d2.mean():+.{nd}f} dn {int((d2<0).sum())}/15 t={t(d2):+.1f} p={flip(d2):.4f} folds "+' '.join(f'{d2[fo==f].mean():+.{nd}f}' for f in range(3)))
    return A
H={m:[r for r in M if r['model']==m] for m in ['hidden','original','pca','pca_clip']}
for m in H:
    print('=====',m)
    for t in ['cDC2','CD14 Mono','CD16 Mono','cDC1','Pre-cDC']:
        table(lambda r:r['groups'][t]['bias'],H[m],t+' mean signed error on cDC2 panel')
    table(lambda r:r['groups']['cDC2']['gain'],H[m],'cDC2 gain (predicted shift / true shift)')
    table(lambda r:r['groups']['cDC2']['mse']/r['groups']['cDC2']['ref'],H[m],'cDC2 panel error / training-mean error')
    table(lambda r:r['groups']['cDC2']['mse']/r['groups']['cDC2']['within'],H[m],'cDC2 panel error / within variance')
    for t in ['CD14 Mono','CD16 Mono','cDC1','Pre-cDC']:
        for g in ['cDC2 panel','all genes']:
            if all(t+'|'+g in r['contrast'] for r in H[m]): table(lambda r:r['contrast'][t+'|'+g],H[m],f'retained cDC2 - {t} difference, {g}')
    table(lambda r:np.mean(r['pool_skill']),H[m],'pooled 40-marker recovery')
