# READ ONLY. Saved hidden-ReLU networks, epoch 100. Trains nothing.
# Two-factor standardization of the sharing score between paired networks (same cells, same starting weights): the neurons' effects on the output come from one network and the remaining error from the other.
# Second, a realizable version: the first network's decoder bias is shifted so that its mean output on the marker genes equals the second network's. No activation and no weight changes.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, time, numpy as np, pandas as pd
from pathlib import Path
from scipy import sparse
t0=time.time(); relu=lambda v:np.maximum(v,0); NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15'); ARMS=['high','low','weighted']
df=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=df.AuthorCellType.to_numpy(),df.donor_id.to_numpy(); out=[]
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); te=np.load(d/'partitions.npz')['test']; panel={'cDC2':np.array(man['panel_local']['cDC2']),'Pre-cDC':np.array(man['panel_local']['Pre-cDC'])}
    cells={(v,t):X[te[(don[te]==v)&(lab[te]==t)]].toarray() for v in man['test_donors'] for t in panel}
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz'); net={}
        for a in ARMS: p=np.load(NEW/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz'); W,b=p['W'].astype(float),p['b'].astype(float); net[a]=(W,b,relu(np.asarray(X[sam[a]]@W.T)).mean(0))
        for v in man['test_donors']:
            r=dict(fold=f,seed=s,donor=str(v),pairs={})
            q={}
            for t,c in panel.items():
                x=cells[v,t]; y=x[:,c]
                for a in ARMS:
                    W,b,m=net[a]; H=relu(x@W.T); pre=H@W[:,c]+b[c]; pred=relu(pre); q[t,a]=dict(y=y,pre=pre,H=H,res=pred-y,D=[relu(pre+(m[u]-H[:,u,None])*W[u,c])-pred for u in range(8)],mean=pred.mean(0))
            for A,B in [('high','low'),('low','high'),('low','weighted'),('weighted','low'),('high','high'),('low','low'),('weighted','weighted')]:
                e={}
                for t,c in panel.items():
                    a=q[t,A]; e[t]=[float((D*D).mean()+2*(q[t,B]['res']*D).mean()) for D in a['D']]
                    # realizable: choose the bias shift that gives network A network B's mean output on these genes in these cells
                    W,_,m=net[A]; lo,hi=np.full(len(c),-5.),np.full(len(c),5.)
                    for _ in range(50): mid=(lo+hi)/2; up=relu(a['pre']+mid).mean(0)<q[t,B]['mean']; lo=np.where(up,mid,lo); hi=np.where(up,hi,mid)
                    z=a['pre']+(lo+hi)/2; z=a['pre'] if A==B else z; pr=relu(z); base=((pr-a['y'])**2).mean(); e[t+'_bias']=[float(((relu(z+(m[u]-a['H'][:,u,None])*W[u,c])-a['y'])**2).mean()-base) for u in range(8)]
                r['pairs'][f'{A}_effects_{B}_error']=e
            out.append(r)
    print('fold',f,round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
