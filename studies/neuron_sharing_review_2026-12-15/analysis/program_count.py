from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Marrow: how many gene programs (independent components from training donors) come back from eight numbers on unseen donors? Programs are uncorrelated in the test cells, so a linear readout can total at most 8.
import json, itertools, numpy as np
R=json.load(open(ROOT/'results/jarvis_eval7.json')); A=['high','low','weighted']
def flip(d):
    d=np.asarray(d,float); sg=np.array(list(itertools.product([1,-1],repeat=len(d)))); return float((np.abs(sg@d/len(d))>=abs(d.mean())-1e-12).mean())
def show(t,m,fn,d=2):
    G={(r['arm'],r['fold'],r['seed']):fn(r) for r in R if r['model']==m}; ks=sorted({k[1:] for k in G}); M=np.array([[G[(a,)+k] for a in A] for k in ks],float); r=M[:,1]-M[:,0]; w=M[:,2]-M[:,1]
    print(f'   {t:60s}',' '.join(f'{x:.{d}f}' for x in M.mean(0)),f'| rarity {r.mean():+.{d+1}f} up {(r>0).sum()}/15 p={flip(r):.3f} | weighting {w.mean():+.{d+1}f} down {(w<0).sum()}/15 p={flip(w):.3f} | range {M.min():.{d}f} to {M.max():.{d}f}')
for K in ['12','20','30']:
    P=[r for r in R if r['model']=='programs' and str(r['K'])==K]; print(f'===== {K} programs; share of variance they span',[round(r['variance'],3) for r in P],'iterations',[r['iterations'] for r in P],'warnings',[r['ica_warnings'] for r in P])
    for m,n in [('hidden','new model'),('original','original model'),('pca','PCA')]:
        print(n); show('programs at least half recovered by the output',m,lambda r:(np.array(r[K]['own'])>=.5).sum(),1); show('programs at least half recovered by the best linear readout',m,lambda r:(np.array(r[K]['linear'])>=.5).sum(),1); show('total recovered, output',m,lambda r:sum(r[K]['own'])); show('total recovered, best linear readout (limit 8)',m,lambda r:sum(r[K]['linear']))
        if m=='pca': show('PCA floored at zero: at least half recovered',m,lambda r:(np.array(r[K]['floored'])>=.5).sum(),1); show('PCA floored at zero: total recovered',m,lambda r:sum(r[K]['floored']))
        else: show('only the ReLU decoder recovers (output>=.5, linear<.5)',m,lambda r:((np.array(r[K]['own'])>=.5)&(np.array(r[K]['linear'])<.5)).sum(),1); show('typical (rms) cosine between program directions',m,lambda r:np.sqrt(np.mean(np.square(r[K]['cos']))))
print('\n===== the 20 programs: cell type with the highest score, share of cells with score above 2 SD, recovery by network output / linear readout / PCA (mean of 15 fits per fold)')
for f in range(3):
    I=[r for r in R if r['model']=='programs' and r['K']==20 and r['fold']==f][0]['info']; M={m:{q:np.mean([r['20'][q] for r in R if r['model']==m and r['fold']==f],0) for q in ['own','linear']} for m in ['hidden','original','pca']}
    for k in np.argsort(-M['hidden']['own']): print(f, f"{I[k]['top'][0][0][:28]:28s} {I[k]['top'][0][1]:5.1f} | {I[k]['top'][1][0][:26]:26s} {I[k]['top'][1][1]:5.1f} | on in {100*I[k]['share_on']:4.1f}% kurtosis {I[k]['kurtosis']:6.1f} | new {M['hidden']['own'][k]:.2f} linear {M['hidden']['linear'][k]:.2f} | original {M['original']['own'][k]:.2f} linear {M['original']['linear'][k]:.2f} | PCA {M['pca']['own'][k]:.2f}")
