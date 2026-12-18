# Read-only reviewer recalculation: selected epochs, convergence, PCA gap. Writes nothing.
import json, glob, os, collections
import numpy as np
root='results/main_fits_v1'
rows=[]
for d in sorted(glob.glob(root+'/f*_s*_d*_*')):
    name=os.path.basename(d); f,s,w,c,m=name.split('_')
    r=json.load(open(d+'/result.json'))
    h=[json.loads(l) for l in open(d+'/history.jsonl')]
    tr=np.array([x['train_mse'] for x in h]); va=np.array([x['validation_mse'] for x in h])
    rows.append(dict(fold=int(f[1:]),seed=int(s[1:]),width=int(w[1:]),cond=c,model=m,best=r['best_epoch'],
        tr300=tr[300],tr400=tr[400],va_best=va.min(),va400=va[400],va0=va[0],tr0=tr[0],tr200=tr[200],tr100=tr[100],
        pca=(json.load(open(d+'/pca_check.json')) if os.path.exists(d+'/pca_check.json') else None)))
g=collections.defaultdict(list)
for r in rows: g[(r['model'],r['width'],r['cond'])].append(r)
print('model width cond | best_epoch mean [min,max] | n_at_400 | rel train drop 300->400 | rel train drop 200->400 | val400/val_best-1')
for k in sorted(g):
    v=g[k]; b=np.array([r['best'] for r in v])
    d34=np.mean([(r['tr300']-r['tr400'])/r['tr400'] for r in v]); d24=np.mean([(r['tr200']-r['tr400'])/r['tr400'] for r in v])
    ov=np.mean([r['va400']/r['va_best']-1 for r in v])
    print(k,'| %.1f [%d,%d] | %d/%d | %.4f | %.4f | %.5f'%(b.mean(),b.min(),b.max(),(b==400).sum(),len(b),d34,d24,ov))
print('\nbest epochs listed (fold,seed): relu d128')
for c in ['high','low','weighted']:
    print(c,[(r['fold'],r['seed'],r['best']) for r in g[('relu',128,c)]])
print('\nbest epochs listed: relu d8')
for c in ['high','low','weighted']:
    print(c,[(r['fold'],r['seed'],r['best']) for r in g[('relu',8,c)]])
print('\nbest epochs listed: linear d8')
for c in ['high','low','weighted']:
    print(c,[(r['fold'],r['seed'],r['best']) for r in g[('linear',8,c)]])
# ReLU train MSE relative to PCA optimum (same fold/seed/cond, width 8)
lin={(r['fold'],r['seed'],r['cond']):r for r in rows if r['model']=='linear'}
print('\nwidth-8 train MSE at epoch 400: relu vs linear vs PCA optimum vs mean predictor (weighted cond uses weighted train loss)')
for c in ['high','low','weighted']:
    out=[]
    for r in g[('relu',8,c)]:
        l=lin[(r['fold'],r['seed'],c)]; p=l['pca']
        out.append((r['tr400'],l['tr400'],p['train_mse'],p['mean_train_mse']))
    out=np.array(out); print(c,'relu %.5f linear %.5f pca %.5f mean %.5f | relu gain as frac of PCA gain %.4f'%(*out.mean(0),((out[:,3]-out[:,0])/(out[:,3]-out[:,2])).mean()))
print('\nwidth-128 relu train mse 400 / val best:')
for c in ['high','low','weighted']:
    v=g[('relu',128,c)]; print(c,'train400 %.5f val_best %.5f val400 %.5f val0 %.5f'%(np.mean([r['tr400'] for r in v]),np.mean([r['va_best'] for r in v]),np.mean([r['va400'] for r in v]),np.mean([r['va0'] for r in v])))
for c in ['high','low','weighted']:
    v=g[('relu',8,c)]; print('d8',c,'train400 %.5f val_best %.5f val400 %.5f val0 %.5f'%(np.mean([r['tr400'] for r in v]),np.mean([r['va_best'] for r in v]),np.mean([r['va400'] for r in v]),np.mean([r['va0'] for r in v])))
