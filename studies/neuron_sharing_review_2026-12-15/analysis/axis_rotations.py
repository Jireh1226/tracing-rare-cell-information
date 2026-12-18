from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np
from math import sqrt
J=json.load(open(ROOT/'results/jarvis_eval.json')); ARMS=['high','low','weighted']
H={(r['fold'],r['seed'],r['arm']):r for r in J['fits'] if r['model']=='hidden'}; O={(r['fold'],r['seed'],r['arm']):r for r in J['fits'] if r['model']=='original'}
print('=== F. Are the axes of the two leading neurons fixed? Rotation by theta inside the plane of the two leaders (hidden-ReLU model)')
for lim in [0.0,1e-6,1e-4,1e-3,1e-2]:
    rng_,span,up,ex=[],[],[],[]
    for k,r in H.items():
        rows=[[0,0,0,0,0,0,r['S']]]+r['rot']; ok=[x for x in rows if x[3]<=lim]
        ang=sorted(x[2] for x in ok); s=[x[6] for x in ok]; rng_.append(max(s)-min(s)); span.append((min(ang),max(ang))); ex.append(len(ok))
    print(f"total test MSE (all cell types, 2,000 genes) may rise by at most {100*lim:.4g}%: mean range of S {np.mean(rng_):.3f}, median {np.median(rng_):.3f}, max {np.max(rng_):.3f}; fits with range > 0.021: {int((np.array(rng_)>0.021).sum())}/45; mean number of allowed 5-degree steps {np.mean(ex)-1:.1f} of 36")
print('-- same, but requiring only that the outputs for cDC2 and precursor test cells stay the same (rms change on the 40 markers)')
for lim in [1e-9,1e-3,1e-2,0.05]:
    rg=[];n=[]
    for k,r in H.items():
        ok=[[0,0,0,0,0,0,r['S']]]+[x for x in r['rot'] if x[5]<=lim]; s=[x[6] for x in ok]; rg.append(max(s)-min(s)); n.append(len(ok)-1)
    print(f"rms output change <= {lim}: mean range of S {np.mean(rg):.3f}, max {np.max(rg):.3f}; fits where some rotation qualifies {int((np.array(n)>0).sum())}/45; range > 0.021 in {int((np.array(rg)>0.021).sum())}/45")
print('-- cost of a 45 degree mix of the two leaders in total test MSE: median',np.round(np.median([x[3] for r in H.values() for x in r['rot'] if abs(x[2])==45])*100,2),'%; of 10 degrees',np.round(np.median([x[3] for r in H.values() for x in r['rot'] if abs(x[2])==10])*100,4),'%, 5 degrees',np.round(np.median([x[3] for r in H.values() for x in r['rot'] if abs(x[2])==5])*100,4),'%')
print('fraction of all test cells in which each leader is on:',np.round(np.mean([[r['on_all'][r['lead'][0]],r['on_all'][r['lead'][1]]] for r in H.values()],0),3),' all eight neurons mean',round(np.mean([r['on_all'] for r in H.values()]),3))
print('leaders on in >=99% of ALL test cells: cDC2 leader',sum(r['on_all'][r['lead'][0]]>=.99 for r in H.values()),'/45  precursor leader',sum(r['on_all'][r['lead'][1]]>=.99 for r in H.values()),'/45; neurons per fit on in >=99%:',round(np.mean([np.sum(np.array(r['on_all'])>=.99) for r in H.values()]),2),' >=95%:',round(np.mean([np.sum(np.array(r['on_all'])>=.95) for r in H.values()]),2))
print('\n=== linear-encoder baseline: S under random rotations that leave the model unchanged')
A=np.array([r['S_random_axes'] for r in O.values()]); print('S as trained: mean',round(np.mean([r['S'] for r in O.values()]),3),' random axes: mean',round(A.mean(),3),' within-fit SD over rotations',round(A.std(1).mean(),3),' mean min-max within a fit',round(A.min(1).mean(),3),round(A.max(1).mean(),3))
def con(d,f):
    X=np.array([[[f(d[(k,s,a)]) for a in ARMS] for s in range(10000,10005)] for k in range(3)]); return X
def rep(nm,X):
    a=X[:,:,1]-X[:,:,0]; b=X[:,:,2]-X[:,:,1]; t=lambda v:v.mean()/(v.std(ddof=1)/sqrt(v.size))
    print(f"{nm:56s} {np.round(X.mean((0,1)),3)} rarity {a.mean():+.3f} t={t(a):+.2f} folds {np.round(a.mean(1),3)} +{int((a>0).sum())}/15 | weight {b.mean():+.3f} t={t(b):+.2f} folds {np.round(b.mean(1),3)} -{int((b<0).sum())}/15")
rep('linear encoder, S on trained axes',con(O,lambda r:r['S'])); rep('linear encoder, S averaged over random axes',con(O,lambda r:np.mean(r['S_random_axes']))); rep('hidden ReLU, S',con(H,lambda r:r['S']))
print('\n=== D. Reconstruction of everything: test MSE on 1,500 cells of all types, 2,000 genes'); rep('hidden ReLU',con(H,lambda r:r['mse_all'])); rep('linear encoder',con(O,lambda r:r['mse_all'])); rep('PCA rank 8 (training fit)',con(H,lambda r:r['mse_all_pca']))
a=con(H,lambda r:r['mse_all'])-con(O,lambda r:r['mse_all']); p=con(H,lambda r:r['mse_all'])-con(H,lambda r:r['mse_all_pca']); print('hidden minus linear encoder: hidden lower in',int((a<0).sum()),'/45; hidden minus PCA: hidden lower in',int((p<0).sum()),'/45; relative difference to PCA',round(float((p/con(H,lambda r:r['mse_all_pca'])).mean()*100),2),'%')
