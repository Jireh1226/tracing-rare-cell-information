from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, math, itertools
R=json.load(open(ROOT/'results/jarvis_eval4.json')); ARMS=['high','low','weighted']; SG=np.array(list(itertools.product([1,-1],repeat=15)))
def flip(x): return float((np.abs(SG@x)>=abs(x.sum())-1e-12).mean())
def table(get,recs,label,nd=3):
    v={(r['fold'],r['seed'],r['arm']):get(r) for r in recs}; ks=sorted({k[:2] for k in v}); A=np.array([[v[k+(a,)] for a in ARMS] for k in ks]); d1,d2=A[:,1]-A[:,0],A[:,2]-A[:,1]
    print(f"{label:60s} "+' '.join(f'{x:.{nd}f}' for x in A.mean(0))+f" | rar {d1.mean():+.{nd}f} up {int((d1>0).sum())}/15 p={flip(d1):.4f} | wt {d2.mean():+.{nd}f} dn {int((d2<0).sum())}/15 p={flip(d2):.4f} | range over fits {A.min():.{nd}f}..{A.max():.{nd}f}")
    return A
f=lambda x:np.array([np.nan if q is None else q for q in x],float)
for m in ['hidden','original']:
    H=[r for r in R if r['model']==m]; print('=====',m)
    table(lambda r:r['self_gain'],H,'median squared weight length, 40 markers',4); table(lambda r:r['self_gain_all'],H,'median squared weight length, 2,000 genes',5)
    for s,nm in [('all','6,000 test marrow cells'),('pair','cDC2 + precursor test cells')]:
        print('--',nm)
        table(lambda r:np.nanmean(f(r[s]['net'])),H,'40 markers: network decoder, mean R2'); table(lambda r:np.nanmean(f(r[s]['lin'])),H,'40 markers: best linear readout of the same activations'); table(lambda r:np.nanmean(f(r[s]['linf'])),H,'40 markers: linear readout floored at zero')
        table(lambda r:np.nanmean(f(r[s]['loo'])),H,"40 markers: own measurement removed from the input"); table(lambda r:np.nanmean(f(r[s]['own'])),H,'40 markers: only its own measurement varies')
        table(lambda r:((f(r[s]['net'])>=.5)&(f(r[s]['lin'])<.5)).sum(),H,'40 markers: recovered only by the ReLU decoder (count)',1); table(lambda r:(f(r[s]['net'])>=.5).sum(),H,'40 markers: network R2>=.5 (count)',1); table(lambda r:(f(r[s]['lin'])>=.5).sum(),H,'40 markers: linear R2>=.5 (count)',1)
        table(lambda r:r[s]['only_relu'],H,'2,000 genes: recovered only by the ReLU decoder (count)',1); table(lambda r:r[s]['net_ok'],H,'2,000 genes: network R2>=.5 (count)',1); table(lambda r:r[s]['lin_ok'],H,'2,000 genes: linear R2>=.5 (count)',1)
        table(lambda r:r[s]['pool_net'],H,'2,000 genes pooled: network'); table(lambda r:r[s]['pool_lin'],H,'2,000 genes pooled: linear readout'); table(lambda r:r[s]['pool_linf'],H,'2,000 genes pooled: linear readout floored')
        table(lambda r:np.nanmean(f(r[s]['net'])[:20]),H,'cDC2 panel only: network'); table(lambda r:np.nanmean(f(r[s]['loo'])[:20]),H,'cDC2 panel only: own measurement removed'); table(lambda r:np.nanmean(f(r[s]['own'])[:20]),H,'cDC2 panel only: only own measurement varies')
        q=np.array([f(r[s]['net'])-f(r[s]['loo']) for r in H]); print('   largest drop in R2 for any single marker in any fit when its own measurement is removed',round(np.nanmax(q),3),'median',round(np.nanmedian(q),4))
