from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import sys; sys.path.insert(0,str(ROOT/'analysis'))
from sharing_score import *
from math import sqrt
rc,rp=arr('hidden',100,'rates','target'),arr('hidden',100,'rates','precursor')
c,p=arr('hidden',100,'mean','target'),arr('hidden',100,'mean','precursor')
I=np.zeros((8,5,3),int); J=np.zeros((8,5,3),int)
for r in ext: I[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['pick_target']; J[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['pick_precursor']
take=lambda a,ix:np.take_along_axis(a,ix[...,None],-1)[...,0]
print('activation rate of all neurons: share of (donor,fit,neuron) with rate>=0.99 in BOTH groups',np.round(((rc>=.99)&(rp>=.99)).mean((0,1,3)),3),' =0 in both',np.round(((rc==0)&(rp==0)).mean((0,1,3)),3))
for nm,K in [('cDC2 leader',I),('precursor leader',J)]:
    a,b=take(rc,K),take(rp,K)
    print(nm,'mean rate in cDC2',np.round(a.mean((0,1)),4),'in precursors',np.round(b.mean((0,1)),4),'| on in >=99% of both groups: donor-fit records',int(((a>=.99)&(b>=.99)).sum()),'/120')
both=(take(rc,I)>=.99)&(take(rp,I)>=.99)&(take(rc,J)>=.99)&(take(rp,J)>=.99)
print('both leaders on in >=99% of both groups:',int(both.sum()),'/120 records; by arm',both.sum((0,1)))
allon=((take(rc,I)==1)&(take(rp,I)==1)&(take(rc,J)==1)&(take(rp,J)==1)); print('both leaders on in every cell of both groups:',int(allon.sum()),'/120')
pos=np.maximum(c,0); sh=pos/pos.sum(-1,keepdims=True); pp=np.maximum(p,0); sp=pp/pp.sum(-1,keepdims=True)
on=(rc>=.99)&(rp>=.99)
print('share of cDC2 damage carried by neurons that are on in >=99% of both groups',np.round((sh*on).sum(-1).mean((0,1)),3),' precursor damage',np.round((sp*on).sum(-1).mean((0,1)),3))
print('joint activity vs random reference by donor: co, random'); co=(rc*rp).sum(-1); ro=rc.sum(-1)*rp.sum(-1)/8
print(np.round(co.mean((0,1)),3),np.round(ro.mean((0,1)),3),'max possible (min of totals)',np.round(np.minimum(rc.sum(-1),rp.sum(-1)).mean((0,1)),3))
F=fitlevel(co-ro); a=F[:,:,1]-F[:,:,0]; b=F[:,:,2]-F[:,:,1]; print('excess co-activity rarity',round(a.mean(),3),'t',round(a.mean()/(a.std(ddof=1)/sqrt(15)),2),'weight',round(b.mean(),3),'t',round(b.mean()/(b.std(ddof=1)/sqrt(15)),2))
print('\n--- cutoff support'); seen={}
for r in obs:
    if r['model']=='hidden' and r['epoch']==100: seen.setdefault(r['fold'],set()).add((r['calls']['vn'],r['calls']['vfp'],r['full_calls']['vfp'],r['pca_calls']['vfp']))
for k,v in sorted(seen.items()): print('fold',k,'validation precursors, allowed positives in use:',v)
print('\n--- AP against its chance level, by donor'); 
ap,ex,pc,pr=[scal('hidden',100,lambda r,k=k:r[k]) for k in ['ap','expression','pca','prevalence']]
print('prevalence by donor',np.round(pr[:,0,0],3)); print('hidden AP by donor (high,low,weighted)\n',np.round(ap.mean(1),4)); print('expression AP by donor',np.round(ex[:,0,0],4))
F=fitlevel(ap); a=F[:,:,1]-F[:,:,0]; b=F[:,:,2]-F[:,:,1]
print('AP rarity',round(a.mean(),4),'t',round(a.mean()/(a.std(ddof=1)/sqrt(15)),2),'pos',int((a>0).sum()),'| weight',round(b.mean(),4),'t',round(b.mean()/(b.std(ddof=1)/sqrt(15)),2))
miss=np.zeros((5,3)); fp=np.zeros((5,3)); miss_all=0
for r in obs:
    if r['model']=='hidden' and r['epoch']==100: miss[r['seed']-10000,ARMS.index(r['arm'])]+=r['calls']['miss']; fp[r['seed']-10000,ARMS.index(r['arm'])]+=r['calls']['fp']
print('missed of 2580 by seed x arm\n',miss.astype(int),'\n%',np.round(100*miss/2580,1),'\nFPR %',np.round(100*fp/1771,2))
print('correlation of missed count with test FPR over the 15 seed-arm runs:',round(np.corrcoef(miss.ravel(),fp.ravel())[0,1],3))
print('\n--- leader replacement vs AP for every neuron: which neuron costs most AP?')
la=np.zeros((8,5,3,8))
for r in obs:
    if r['model']=='hidden' and r['epoch']==100: la[r['donor'],r['seed']-10000,ARMS.index(r['arm'])]=r['lost_AP']
G=np.stack([la[:3].mean(0),la[3:5].mean(0),la[5:].mean(0)]); It=np.stack([I[0],I[3],I[5]]); Jt=np.stack([J[0],J[3],J[5]])
top=G.argmax(-1); print('neuron with largest mean AP loss is the cDC2 leader in',int((top==It).sum()),'/45, the precursor leader in',int((top==Jt).sum()),'/45'); print('mean AP loss: cDC2 leader',np.round(take(la,I).mean((0,1)),4),'precursor leader',np.round(take(la,J).mean((0,1)),4),'largest of eight',np.round(la.max(-1).mean((0,1)),4))
