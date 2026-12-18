from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, itertools
from math import sqrt
J=json.load(open(ROOT/'results/jarvis_eval.json')); ARMS=['high','low','weighted']
def tab(model): return {(r['fold'],r['seed'],r['arm']):r for r in J['fits'] if r['model']==model}
H,O=tab('hidden'),tab('original')
def con(d,f):  # f(rec, donor) -> scalar; donors equally weighted inside the fold
    return np.array([[[np.mean([f(d[(k,s,a)],D) for D in d[(k,s,a)]['donors']]) for a in ARMS] for s in range(10000,10005)] for k in range(3)])
def flip(v): v=v.ravel(); s=np.array(list(itertools.product([1,-1],repeat=len(v)))); return np.mean(abs((s*v).mean(1))>=abs(v.mean())-1e-12)
def rep(nm,X):
    a=X[:,:,1]-X[:,:,0]; b=X[:,:,2]-X[:,:,1]; t=lambda v:v.mean()/(v.std(ddof=1)/sqrt(v.size))
    print(f"{nm:60s} {np.round(X.mean((0,1)),3)} rar {a.mean():+.3f} t={t(a):+.2f} folds {np.round(a.mean(1),3)} +{int((a>0).sum())}/15 seeds t={t(a.mean(0)):+.1f}| wt {b.mean():+.3f} t={t(b):+.2f} folds {np.round(b.mean(1),3)} -{int((b<0).sum())}/15 seeds t={t(b.mean(0)):+.1f}")
A=lambda x:np.array(x)
def share(d): d=np.maximum(d,0); return d/d.sum()
Sf=lambda u,v:float(np.minimum(share(u),share(v)).sum())
for nm,d in [('HIDDEN ReLU',H),('LINEAR ENCODER',O)]:
    print('=================',nm)
    g=lambda D,i:D['g'][i]
    print('-- split of the single-neuron damage on the cDC2 panel (fraction of training-mean error)')
    rep('sum of damages',con(d,lambda r,D:(A(g(D,0)['own'])+A(g(D,0)['cross'])).sum()/g(D,0)['ref']))
    rep('  own output displacement',con(d,lambda r,D:A(g(D,0)['own']).sum()/g(D,0)['ref']))
    rep('  coupling to the remaining error',con(d,lambda r,D:A(g(D,0)['cross']).sum()/g(D,0)['ref']))
    rep('damage when all eight are replaced together',con(d,lambda r,D:(g(D,0)['allmean']-g(D,0)['intact'])/g(D,0)['ref']))
    rep('interaction (all together minus sum of single)',con(d,lambda r,D:(g(D,0)['allmean']-g(D,0)['intact']-(A(g(D,0)['own'])+A(g(D,0)['cross'])).sum())/g(D,0)['ref']))
    rep('   same for the precursor panel',con(d,lambda r,D:(g(D,1)['allmean']-g(D,1)['intact']-(A(g(D,1)['own'])+A(g(D,1)['cross'])).sum())/g(D,1)['ref']))
    rep('leader removed alone',con(d,lambda r,D:g(D,0)['leader_only_removed']/g(D,0)['ref']))
    rep('seven others removed together',con(d,lambda r,D:g(D,0)['others_removed']/g(D,0)['ref']))
    rep('leader own displacement',con(d,lambda r,D:g(D,0)['own'][r['lead'][0]]/g(D,0)['ref']))
    rep('others own displacement, summed',con(d,lambda r,D:(sum(g(D,0)['own'])-g(D,0)['own'][r['lead'][0]])/g(D,0)['ref']))
    print('-- H1/H2 score under other replacements and an exact Shapley split (sums to the joint effect)')
    rep('S, mean replacement (primary)',con(d,lambda r,D:Sf(A(g(D,0)['own'])+A(g(D,0)['cross']),A(g(D,1)['own'])+A(g(D,1)['cross']))))
    rep('S, own displacement only',con(d,lambda r,D:Sf(g(D,0)['own'],g(D,1)['own'])))
    rep('S, Shapley',con(d,lambda r,D:Sf(g(D,0)['phi'],g(D,1)['phi'])))
    rep('S, value from a random cell of the OTHER population',con(d,lambda r,D:Sf(g(D,0)['swap'],g(D,1)['swap'])))
    rep('S, value from another cell of the SAME population',con(d,lambda r,D:Sf(g(D,0)['same'],g(D,1)['same'])))
    rep('Shapley share of the cDC2 leader',con(d,lambda r,D:share(g(D,0)['phi'])[r['lead'][0]]))
    rep('Shapley share of cDC2 effect on precursor leader',con(d,lambda r,D:share(g(D,0)['phi'])[r['lead'][1]]))
    rep('Shapley leader, absolute',con(d,lambda r,D:g(D,0)['phi'][r['lead'][0]]/g(D,0)['ref'])); rep('Shapley seven others, absolute',con(d,lambda r,D:(sum(g(D,0)['phi'])-g(D,0)['phi'][r['lead'][0]])/g(D,0)['ref']))
    neg=[np.minimum(g(D,i)['phi'],0).sum()/-np.maximum(g(D,i)['phi'],0).sum() for r in d.values() for D in r['donors'] for i in (0,1)]; print('   Shapley negative mass / positive mass: mean',round(float(np.mean(neg)),3),' max',round(float(np.max(neg)),3))
    print('-- what is being reconstructed? (cDC2 cells, cDC2 panel)')
    rep('improvement over training mean of all cells',con(d,lambda r,D:1-g(D,0)['intact']/g(D,0)['ref']))
    rep('model error / error of predicting the cDC2 training mean',con(d,lambda r,D:g(D,0)['intact']/g(D,0)['typemean']))
    rep('model error / within-donor cDC2 variance',con(d,lambda r,D:g(D,0)['intact']/g(D,0)['within']))
    rep('improvement over training mean from cDC2 type mean alone',con(d,lambda r,D:1-g(D,0)['typemean']/g(D,0)['ref']))
    rep('rank-8 PCA: improvement over training mean',con(d,lambda r,D:1-g(D,0)['pca']/g(D,0)['ref']))
    rep('precursors: model error / precursor-mean error',con(d,lambda r,D:g(D,1)['intact']/g(D,1)['typemean']))
    rep('mean signed error on the cDC2 panel (prediction - truth)',con(d,lambda r,D:np.mean(g(D,0)['bias'])))
    print('-- 40 markers on both populations together'); rep('network, share of pooled variation',con(d,lambda r,D:D['pool_skill'])); rep('rank-8 PCA fitted on the same training cells',con(d,lambda r,D:D['pool_skill_pca']))
    print('-- identification against EVERY other marrow cell type on test donors'); rep('AP, cDC2 vs all other types',con(d,lambda r,D:D['ap_all'])); rep('AP, PCA',con(d,lambda r,D:D['ap_all_pca']))
print('AP on original measurements vs all types, by donor',[{k:round(v,3) for k,v in F['ap_all_expression'].items()} for F in J['folds']],' mean',round(float(np.mean([v for F in J['folds'] for v in F['ap_all_expression'].values()])),3)); print('prevalence',[{k:round(v,4) for k,v in F['prev_all'].items()} for F in J['folds']])
