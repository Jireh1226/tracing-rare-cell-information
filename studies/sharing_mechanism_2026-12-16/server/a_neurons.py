# READ ONLY. Saved hidden-ReLU networks of the sharing experiment (45 fits, three checkpoints). Trains nothing; writes JSON to stdout.
# For every neuron: damage under three reference activations, split exactly into the neuron's own effect on the output and its coupling with the existing error,
# and the signed share of the true marker elevation that the neuron supplies (exact and additive before the output ReLU, free of reconstruction error).
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, time, numpy as np, pandas as pd
from pathlib import Path
from scipy import sparse
t0=time.time(); relu=lambda v:np.maximum(v,0); NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15'); ARMS=['high','low','weighted']
df=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=df.AuthorCellType.to_numpy(),df.donor_id.to_numpy(); out=[]; match=[]
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); te=np.load(d/'partitions.npz')['test']; mx=np.load(d/'training_reference_mean.npy').astype(float)
    cols=dict(cDC2=np.array(man['panel_local']['cDC2']),pre=np.array(man['panel_local']['Pre-cDC']),all=np.arange(2000)); rng=np.random.default_rng(f); keep={}
    for v in man['test_donors']:
        for t in ['cDC2','Pre-cDC','CD14 Mono']:
            q=te[(don[te]==v)&(lab[te]==t)]; keep[v,t]=X[np.sort(rng.permutation(q)[:1500])].toarray()
    some=X[np.sort(rng.permutation(te)[:6000])]
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz'); common=X[sam['high']]; act={}
        for a in ARMS:
            Xs=X[sam[a]]
            for ep in (25,50,100):
                p=np.load(NEW/'fits'/f'f{f}_s{s}_d8_{a}_relu'/f'checkpoint_{ep:04d}.npz'); W,b=p['W'].astype(float),p['b'].astype(float); h=lambda v:relu(np.asarray(v@W.T)); refs=dict(own_mean=h(Xs).mean(0),common_cells=h(common).mean(0),zero=np.zeros(8))
                if ep==100: act[a]=h(some)
                for v in man['test_donors']:
                    for t,g in [('cDC2','cDC2'),('Pre-cDC','pre'),('CD14 Mono','cDC2'),('cDC2','all'),('Pre-cDC','all')]:
                        if ep!=100 and g=='all': continue
                        x=keep[v,t]; c=cols[g]; y=x[:,c]; H=h(x); V=W[:,c]; pre=H@V+b[c]; pred=relu(pre); res=pred-y; e=y.mean(0)-mx[c]; n2=e@e
                        r=dict(fold=f,seed=s,arm=a,epoch=ep,donor=str(v),cells=t,genes=g,n=len(x),mse=float((res**2).mean()),signed_error=float(res.mean()),gain=float((pred.mean(0)-mx[c])@e/n2),relu_part=float((pred.mean(0)-pre.mean(0))@e/n2),activity=H.mean(0).tolist(),on=(H>0).mean(0).tolist(),length=np.linalg.norm(V,axis=1).tolist())
                        for k,m in refs.items():
                            D=[relu(pre+(m[u]-H[:,u,None])*V[u])-pred for u in range(8)]; r[k]=dict(own=[float((q*q).mean()) for q in D],coupling=[float(2*(res*q).mean()) for q in D],signed=((H.mean(0)-m)[:,None]*V@e/n2).tolist(),base=float((m@V+b[c]-mx[c])@e/n2))
                        out.append(r)
        cc=lambda A,B:(lambda a_,b_:(a_.T@b_/len(a_)).tolist())((A-A.mean(0))/np.maximum(A.std(0),1e-12),(B-B.mean(0))/np.maximum(B.std(0),1e-12)); match.append(dict(fold=f,seed=s,high_low=cc(act['high'],act['low']),low_weighted=cc(act['low'],act['weighted'])))
    print('fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(dict(rows=out,match=match),sys.stdout)
