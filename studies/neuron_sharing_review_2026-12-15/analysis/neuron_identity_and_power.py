from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Follow the SAME neuron index through the three paired fits (same initial weights, batch order, fold)
import sys; sys.path.insert(0,str(ROOT/'analysis'))
from sharing_score import *
from math import sqrt
c,p=arr('hidden',100,'mean','target'),arr('hidden',100,'mean','precursor')
refc=scal('hidden',100,lambda r:r['target']['ref']); refp=scal('hidden',100,lambda r:r['precursor']['ref'])
rel=np.maximum(c/refc[...,None],0); relp=np.maximum(p/refp[...,None],0)
I=np.zeros((8,5,3),int); J=np.zeros((8,5,3),int)
for r in ext: I[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['pick_target']; J[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['pick_precursor']
take=lambda a,ix:np.take_along_axis(a,ix[...,None],-1)[...,0]
def rep(nm,x):
    F=fitlevel(x); a=F[:,:,1]-F[:,:,0]; b=F[:,:,2]-F[:,:,1]
    print(f"{nm:62s} {np.round(x.mean((0,1)),3)} rarity {a.mean():+.3f} t={a.mean()/(a.std(ddof=1)/sqrt(15)):+.2f} +{int((a>0).sum())}/15 | weight {b.mean():+.3f} t={b.mean()/(b.std(ddof=1)/sqrt(15)):+.2f} +{int((b>0).sum())}/15")
I0=np.repeat(I[:,:,:1],3,2); J0=np.repeat(J[:,:,:1],3,2)
rep('neuron that leads for cDC2 at 5%: cDC2 damage',take(rel,I0)); rep('   same neuron: precursor damage',take(relp,I0))
rep('neuron that leads for precursors at 5%: cDC2 damage',take(rel,J0)); rep('   same neuron: precursor damage',take(relp,J0))
# correlation of the whole 8-vector of damages between paired fits, versus between different seeds
def corr(u,v): u=u-u.mean(-1,keepdims=True); v=v-v.mean(-1,keepdims=True); return (u*v).sum(-1)/np.sqrt((u**2).sum(-1)*(v**2).sum(-1))
print('profile correlation over the eight neurons, paired fits: high-low',round(corr(rel[:,:,0],rel[:,:,1]).mean(),3),'low-weighted',round(corr(rel[:,:,1],rel[:,:,2]).mean(),3),'high-weighted',round(corr(rel[:,:,0],rel[:,:,2]).mean(),3))
d=[corr(rel[:,a,k],rel[:,b,k]).mean() for k in range(3) for a in range(5) for b in range(5) if a!=b]; print('   different seeds, same index and condition:',round(float(np.mean(d)),3))
# restrict to the fits whose leaders are the same index in all three arms
fi=[0,3,5]; fm=np.array([0,0,0,1,1,2,2,2])
keep=np.array([[len(set(I[fi[f],s]))==1 and len(set(J[fi[f],s]))==1 for s in range(5)] for f in range(3)]); print('fold-seed sets with both leaders unchanged in all three arms:',int(keep.sum()),'/15')
S0=S(c,p); F=fitlevel(S0); own=fitlevel(take(c.clip(0)/c.clip(0).sum(-1,keepdims=True),I)); 
print(' S in those sets',np.round(F[keep].mean(0),3),' in the others',np.round(F[~keep].mean(0),3)); print(' cDC2 leader share in those sets',np.round(own[keep].mean(0),3),' others',np.round(own[~keep].mean(0),3))
a=own[:,:,1]-own[:,:,0]; print(' leader-share change with rarity: unchanged-leader sets',np.round(a[keep],3),' changed-leader sets',np.round(a[~keep],3))
# variance of S: how much is seed/init, fold, arm
F=fitlevel(S0); print('S by fold x seed (avg over arms)\n',np.round(F.mean(2),3)); g=F.mean(); ssT=((F-g)**2).sum(); ssA=15*((F.mean((0,1))-g)**2).sum(); ssFS=3*((F.mean(2)-g)**2).sum(); print('share of variance in S over 45 fits: condition',round(ssA/ssT,4),' fold-seed',round(ssFS/ssT,3),' remainder',round(1-(ssA+ssFS)/ssT,3)); print('S range over 45 fits',round(F.min(),3),round(F.max(),3))
# power
for nm,x in [('mean replacement',S0)]:
    F=fitlevel(x); a=(F[:,:,1]-F[:,:,0]); sd=a.std(ddof=1); n=15; print('SD of paired change',round(sd,3),' smallest change detectable with 80% power at 15 pairs ~',round(2.8*sd/sqrt(n),3),'; pairs needed for 0.021:',int(np.ceil((2.8*sd/0.0207)**2)),'; with 40 seeds x 3 folds detectable',round(2.8*sd/sqrt(120),3))
