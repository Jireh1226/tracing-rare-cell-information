from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, itertools, numpy as np
T=str(PROJECT/'neuron_sharing_2026-12-15/tests')+'/'
obs=json.load(open(T+'observed.json'))['rows']; ext=json.load(open(T+'extra.json'))['rows']
ARMS=['high','low','weighted']; SEEDS=range(10000,10005)
fold_of=lambda d:0 if d<3 else (1 if d<5 else 2)
def arr(model,epoch,what,grp):
    out=np.zeros((8,5,3,8))
    for r in obs:
        if r['model']==model and r['epoch']==epoch:
            out[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r[grp][what]
    return out
def scal(model,epoch,f):
    out=np.zeros((8,5,3))
    for r in obs:
        if r['model']==model and r['epoch']==epoch: out[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=f(r)
    return out
def S(c,p):
    c,p=np.maximum(c,0),np.maximum(p,0); c=c/c.sum(-1,keepdims=True); p=p/p.sum(-1,keepdims=True)
    return np.minimum(c,p).sum(-1)
def fitlevel(x):  # donors -> fits (fold,seed,arm), donors equally weighted inside a fold
    return np.stack([x[:3].mean(0),x[3:5].mean(0),x[5:].mean(0)])   # fold,seed,arm
def describe(name,x):
    m=x.mean((0,1)); F=fitlevel(x); d1=x[:,:,1]-x[:,:,0]; d2=x[:,:,2]-x[:,:,1]
    f1=F[:,:,1]-F[:,:,0]; f2=F[:,:,2]-F[:,:,1]
    print(f"{name:34s} means {np.round(m,4)} | rarity {d1.mean():+.4f} folds {np.round(f1.mean(1),3)} fit-SD {f1.std(ddof=1):.3f} +{int((f1>0).sum())}/15 | weight {d2.mean():+.4f} folds {np.round(f2.mean(1),3)} fit-SD {f2.std(ddof=1):.3f} -{int((f2<0).sum())}/15")
    return f1,f2
if __name__=='__main__':
    c,p=arr('hidden',100,'mean','target'),arr('hidden',100,'mean','precursor')
    f1,f2=describe('S mean-replacement (primary)',S(c,p))
    cz,pz=arr('hidden',100,'zero','target'),arr('hidden',100,'zero','precursor')
    g1,g2=describe('S zero-silencing',S(cz,pz))
    print('\nrarity change of S by fold x seed (mean replacement):\n',np.round(f1,3)); print('weighting change:\n',np.round(f2,3))
    print('\nrarity change by fold x seed (zeroing):\n',np.round(g1,3)); print('weighting change:\n',np.round(g2,3))
    # t-type summary with fold as block, and seed-averaged (5 seeds share initial weights and batch order over folds)
    from math import sqrt
    for nm,f in [('rarity mean',f1),('weight mean',f2),('rarity zero',g1),('weight zero',g2)]:
        n=f.size; se=f.std(ddof=1)/sqrt(n)
        s=f.mean(0); se_s=s.std(ddof=1)/sqrt(5)
        # exact sign flip over 15 fits
        v=f.ravel(); obsv=v.mean(); signs=np.array(list(itertools.product([1,-1],repeat=15))); null=(signs*v).mean(1)
        print(f"{nm}: mean {f.mean():+.4f}  SE over 15 fits {se:.4f}  t={f.mean()/se:.2f}  two-sided sign-flip p={np.mean(abs(null)>=abs(obsv)-1e-12):.3f} | over 5 seed means {s.mean():+.4f} SE {se_s:.4f} t={s.mean()/se_s:.2f}; seeds {np.round(s,3)}")
