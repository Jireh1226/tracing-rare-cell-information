from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import sys; sys.path.insert(0,str(ROOT/'analysis'))
from sharing_score import *
from math import sqrt
c,p=arr('hidden',100,'mean','target'),arr('hidden',100,'mean','precursor')
refc=scal('hidden',100,lambda r:r['target']['ref']); intact=scal('hidden',100,lambda r:r['target']['intact'])
la=np.zeros((8,5,3,8)); 
for r in obs:
    if r['model']=='hidden' and r['epoch']==100: la[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['lost_AP']
I=np.zeros((8,5,3),int); J=np.zeros((8,5,3),int)
for r in ext: I[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['pick_target']; J[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['pick_precursor']
take=lambda a,ix:np.take_along_axis(a,ix[...,None],-1)[...,0]
# choose the AP-critical neuron on the other test donors of the fold, score on the left-out donor
folds=[[0,1,2],[3,4],[5,6,7]]; loo=np.zeros((8,5,3)); pick=np.zeros((8,5,3),int)
for f in folds:
    for d in f:
        o=[e for e in f if e!=d]; k=la[o].mean(0).argmax(-1); pick[d]=k; loo[d]=np.take_along_axis(la[d],k[...,None],-1)[...,0]
print('AP loss from the neuron chosen on the OTHER donors of the fold:',np.round(loo.mean((0,1)),4),' vs the cDC2 reconstruction leader',np.round(take(la,I).mean((0,1)),4))
print('chosen AP neuron equals the cDC2 leader in',int((pick==I).sum()),'/120, the precursor leader',int((pick==J).sum()),'/120, neither',int(((pick!=I)&(pick!=J)).sum()),'/120')
def both(nm,x):
    F=fitlevel(x); a=F[:,:,1]-F[:,:,0]; b=F[:,:,2]-F[:,:,1]
    t=lambda v:v.mean()/(v.std(ddof=1)/sqrt(len(v)))
    import itertools
    def flip(v): s=np.array(list(itertools.product([1,-1],repeat=len(v)))); return np.mean(abs((s*v).mean(1))>=abs(v.mean())-1e-12)
    print(f"{nm:44s} {np.round(x.mean((0,1)),3)} rarity {a.mean():+.3f}: 15 fits t={t(a.ravel()):+.2f} p={flip(a.ravel()):.4f}; 5 seeds {np.round(a.mean(0),3)} t={t(a.mean(0)):+.2f} | weight {b.mean():+.3f}: t={t(b.ravel()):+.2f} p={flip(b.ravel()):.4f}; seeds {np.round(b.mean(0),3)} t={t(b.mean(0)):+.2f}")
rel=np.maximum(c/refc[...,None],0); tot=rel.sum(-1); sh=rel/tot[...,None]
both('S',S(c,p)); both('cDC2 leader share',take(sh,I)); both('cDC2 leader absolute',take(rel,I)); both('precursor leader share of cDC2 damage',take(sh,J)); both('precursor leader absolute',take(rel,J))
both('all but the cDC2 leader, absolute',tot-take(rel,I)); both('six others absolute',tot-take(rel,I)-take(rel,J)); both('sum of increases',tot); both('marker improvement',1-intact/refc); both('sum / improvement',tot/(1-intact/refc))
for model,ep in [('hidden',50),('hidden',25),('original',100)]:
    cc=arr(model,ep,'mean','target'); r0=scal(model,ep,lambda r:r['target']['ref']); i0=scal(model,ep,lambda r:r['target']['intact']); both(f'sum / improvement, {model} epoch {ep}',np.maximum(cc/r0[...,None],0).sum(-1)/(1-i0/r0))
# same for the precursor panel: is the effect specific to the rarefied population?
rp0=scal('hidden',100,lambda r:r['precursor']['ref']); ip=scal('hidden',100,lambda r:r['precursor']['intact']); tp=np.maximum(p/rp0[...,None],0).sum(-1); both('precursor panel: sum / improvement',tp/(1-ip/rp0)); both('precursor panel: improvement',1-ip/rp0)
# which side drives S: swap one side between arms
def Sx(a,b): return S(a,b)
hh=S(c[:,:,0],p[:,:,0]); lh=S(c[:,:,1],p[:,:,0]); hl=S(c[:,:,0],p[:,:,1]); ll=S(c[:,:,1],p[:,:,1])
fl=lambda v:np.stack([v[:3].mean(0),v[3:5].mean(0),v[5:].mean(0)])
for nm,v in [('both sides change',ll-hh),('only the cDC2 profile changes',lh-hh),('only the precursor profile changes',hl-hh)]:
    f=fl(v); print(f'{nm:40s} {f.mean():+.4f} t={f.mean()/(f.std(ddof=1)/sqrt(15)):+.2f} folds {np.round(f.mean(1),3)}')
