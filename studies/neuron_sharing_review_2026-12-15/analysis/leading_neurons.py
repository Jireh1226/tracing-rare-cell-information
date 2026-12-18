from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import sys; sys.path.insert(0,str(ROOT/'analysis'))
from sharing_score import *
from math import sqrt
c,p=arr('hidden',100,'mean','target'),arr('hidden',100,'mean','precursor')
refc=scal('hidden',100,lambda r:r['target']['ref']); refp=scal('hidden',100,lambda r:r['precursor']['ref'])
intact=scal('hidden',100,lambda r:r['target']['intact'])
I=np.zeros((8,5,3),int); J=np.zeros((8,5,3),int)
for r in ext: I[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['pick_target']; J[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['pick_precursor']
pos=np.maximum(c,0); tot=pos.sum(-1); share=pos/tot[...,None]
take=lambda a,ix:np.take_along_axis(a,ix[...,None],-1)[...,0]
own,oth=take(share,I),take(share,J); rest=1-own-oth; six=rest/6
def rep(nm,x):
    F=fitlevel(x); a=F[:,:,1]-F[:,:,0]; b=F[:,:,2]-F[:,:,1]
    print(f"{nm:46s} {np.round(x.mean((0,1)),4)}  rarity {a.mean():+.4f} t={a.mean()/(a.std(ddof=1)/sqrt(15)):+.2f} folds {np.round(a.mean(1),3)} +{int((a>0).sum())}/15 | weight {b.mean():+.4f} t={b.mean()/(b.std(ddof=1)/sqrt(15)):+.2f} folds {np.round(b.mean(1),3)} -{int((b<0).sum())}/15")
    return a,b
print('--- relative shares of cDC2 damage')
rep('cDC2 leader',own); rep('precursor leader',oth); rep('six others, total',rest); rep('six others, per neuron',six)
rep('precursor leader minus mean of six others',oth-six)
print('--- absolute, as fraction of training-mean error')
rel=c/refc[...,None]; relp=np.maximum(rel,0)
rep('cDC2 leader, absolute',take(rel,I)); rep('precursor leader, absolute',take(rel,J)); rep('six others, absolute total',relp.sum(-1)-take(relp,I)-take(relp,J))
rep('sum of positive increases',relp.sum(-1)); rep('intact improvement',1-intact/refc); rep('sum of increases / intact improvement',relp.sum(-1)/(1-intact/refc))
rep('signed sum of all eight / intact improvement',rel.sum(-1)/(1-intact/refc))
print('--- absolute shared damage (sensitivity named in design.md)')
rp=np.maximum(p/refp[...,None],0); ab=np.minimum(relp,rp).sum(-1)
rep('sum of min(absolute)',ab); rep('  as a share of cDC2 damage',ab/relp.sum(-1))
# even-spread expectation
F=fitlevel(own); lost=-(F[:,:,1]-F[:,:,0]).mean(); G=fitlevel(oth); gain=(G[:,:,1]-G[:,:,0]).mean(); H=fitlevel(rest); g6=(H[:,:,1]-H[:,:,0]).mean()
print(f'fit-level: leader lost {lost:.4f}; precursor leader gained {gain:.4f}; six others gained {g6:.4f} in total = {g6/6:.4f} each; even spread over seven would be {lost/7:.4f} each')
m=lambda x:x.mean((0,1))
print('donor-weighted: leader lost',round(m(own)[0]-m(own)[1],4),' precursor leader gained',round(m(oth)[1]-m(oth)[0],4),' six others each gained',round((m(rest)[1]-m(rest)[0])/6,4))
print('--- negative increases removed by clipping')
for nm,a in [('cDC2 panel',c),('precursor panel',p)]:
    neg=np.minimum(a,0); print(nm,'share of neurons with a negative increase by arm',np.round((a<0).mean((0,1,3)),3),' |negative|/positive total',np.round((-neg.sum(-1)/np.maximum(a,0).sum(-1)).mean((0,1)),4),' max',round(float((-neg.sum(-1)/np.maximum(a,0).sum(-1)).max()),3))
print('--- does the same neuron index lead in paired fits (same initial weights)?')
fi=[0,3,5]
for nm,K in [('cDC2 leader',I),('precursor leader',J)]:
    K=K[fi]; print(nm,'same index high=low',int((K[:,:,0]==K[:,:,1]).sum()),'/15  low=weighted',int((K[:,:,1]==K[:,:,2]).sum()),'/15  high=weighted',int((K[:,:,0]==K[:,:,2]).sum()),'/15  (chance 1.9)')
print('cDC2 leader index by fold x seed (high, low, weighted)'); 
for k in range(3): print(k,[tuple(int(v) for v in I[fi[k],s]) for s in range(5)],'  precursor',[tuple(int(v) for v in J[fi[k],s]) for s in range(5)])
