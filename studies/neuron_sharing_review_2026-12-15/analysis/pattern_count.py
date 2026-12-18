from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
# Marrow: how many uncorrelated expression patterns (principal components of 6,000 test cells) does each eight-number representation carry? A linear readout of eight numbers can total at most 8.
import json, itertools, numpy as np
R=json.load(open(ROOT/'results/jarvis_eval6.json')); A=['high','low','weighted']; S=[r for r in R if r['model']=='spectrum']; Q=[r for r in R if r['model']!='spectrum']
print('share of test variance by component, mean of 3 folds: first 8',np.round(np.mean([np.sum(r['share'][:8]) for r in S]),3),'| components 9 to 20',np.round(np.mean([np.sum(r['share'][8:20]) for r in S]),3),'| 21 to 200',np.round(np.mean([np.sum(r['share'][20:200]) for r in S]),3))
def flip(d):
    d=np.asarray(d); n=len(d); sg=np.array(list(itertools.product([1,-1],repeat=n))); return float((np.abs(sg@d/n)>=abs(d.mean())-1e-12).mean())
def get(m,fn): return {(r['arm'],r['fold'],r['seed']):fn(r) for r in Q if r['model']==m}
def show(t,m,fn,d=2):
    G=get(m,fn); ks=sorted({k[1:] for k in G}); M=np.array([[G[(a,)+k] for a in A] for k in ks]); r=M[:,1]-M[:,0]; w=M[:,2]-M[:,1]
    print(f'{t:66s}',' '.join(f'{x:.{d}f}' for x in M.mean(0)),f'| rarity {r.mean():+.{d+1}f} up {(r>0).sum()}/15 p={flip(r):.3f} | weighting {w.mean():+.{d+1}f} down {(w<0).sum()}/15 p={flip(w):.3f} | range {M.min():.{d}f} to {M.max():.{d}f}')
for m,n in [('hidden','new model, h=ReLU(Wx)'),('original','original model, h=Wx'),('pca','PCA, eight components')]:
    print('=====',n)
    for K in [20,50,200]:
        show(f'patterns carried by the output, first {K} components',m,lambda r:sum(r['own'][:K]))
        if m=='pca': show('   PCA with its output floored at zero',m,lambda r:sum(r['floored'][:K]))
        else: show('   output before the decoder ReLU',m,lambda r:sum(r['before_relu'][:K]))
        show('   best linear readout of the same eight numbers (limit 8)',m,lambda r:sum(r['linear'][:K]))
    show('components with at least half their variance in the output',m,lambda r:int((np.array(r['own'])>=.5).sum()),1)
    show('top eight components: share readable by a linear readout',m,lambda r:np.mean(r['linear'][:8]))
    if m!='pca':
        show('activations predicted from eight PCA scores (R2, mean of 8)',m,lambda r:np.mean(r['activations_from_pca']))
        show('outputs the decoder ReLU sets to zero',m,lambda r:r['outputs_at_zero']); show('   true zeros in the data',m,lambda r:r['true_zeros']); show('   true zeros predicted as zero',m,lambda r:r['zero_hit']); show('   nonzero values predicted as zero',m,lambda r:r['zero_miss'])
    print('   output, components 1 to 14:',np.round(np.mean([r['own'][:14] for r in Q if r['model']==m],0),2)); print('   linear, components 1 to 14:',np.round(np.mean([r['linear'][:14] for r in Q if r['model']==m],0),2))
