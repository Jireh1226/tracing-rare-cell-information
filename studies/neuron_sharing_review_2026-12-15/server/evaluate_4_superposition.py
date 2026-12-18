# READ ONLY fourth pass: (A) network decoder versus the best linear readout of the same eight activations; (B) is a gene predicted from its own measurement or from other genes
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
t0=time.time(); relu=lambda v:np.maximum(v,0)
NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15')
df=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab=df.AuthorCellType.to_numpy()
out=[]
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); te=np.load(d/'partitions.npz')['test']; cols=[np.array(man['panel_local'][k]) for k in ['cDC2','Pre-cDC']]; both=np.concatenate(cols)
    rng=np.random.default_rng(5+f); sub=np.sort(rng.permutation(te)[:6000]); pair=te[np.isin(lab[te],['cDC2','Pre-cDC'])]; XA,XP=X[sub].toarray(),X[pair].toarray(); vA,vP=XA.var(0),XP.var(0); ok=vA>0
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low','weighted']:
            rows=sam[a]; wt=sam['weights'] if a=='weighted' else np.ones(len(rows)); Xs=X[rows]; mu=np.asarray(Xs.T@wt).ravel()/wt.sum()
            for model in ['hidden','original']:
                p=np.load((NEW if model=='hidden' else OLD)/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz'); W,b=p['W'].astype(float),p['b'].astype(float); act=relu if model=='hidden' else (lambda v:v)
                H=act(np.asarray(Xs@W.T)); A=np.c_[H,np.ones(len(H))]; B=np.linalg.solve(A.T@(A*wt[:,None]),np.asarray((Xs.T@(A*wt[:,None]))).T)
                r=dict(model=model,fold=f,seed=s,arm=a,self_gain=float(np.median(np.square(W[:,both]).sum(0))),self_gain_all=float(np.median(np.square(W).sum(0))))
                for nm,Y,v in [('all',XA,vA),('pair',XP,vP)]:
                    P=Y@W.T; Z=act(P); net=1-np.square(relu(Z@W+b)-Y).mean(0)/np.where(v>0,v,np.inf); L=np.c_[Z,np.ones(len(Z))]@B; lin=1-np.square(L-Y).mean(0)/np.where(v>0,v,np.inf); linf=1-np.square(relu(L)-Y).mean(0)/np.where(v>0,v,np.inf)
                    c=ok if nm=='all' else (v>0)
                    r[nm]=dict(net=net[both].tolist(),lin=lin[both].tolist(),linf=linf[both].tolist(),genes=int(c.sum()),only_relu=int(((net>=.5)&(lin<.5)&c).sum()),lin_ok=int(((lin>=.5)&c).sum()),net_ok=int(((net>=.5)&c).sum()),mean_net=float(net[c].mean()),mean_lin=float(lin[c].mean()),mean_linf=float(linf[c].mean()),pool_net=float(1-np.square(relu(Z@W+b)-Y).sum()/(v.sum()*len(Y))),pool_lin=float(1-np.square(L-Y).sum()/(v.sum()*len(Y))),pool_linf=float(1-np.square(relu(L)-Y).sum()/(v.sum()*len(Y))),net_beats_lin=int(((net>lin)&c).sum()))
                    full=[];loo=[];own=[]; base=W@mu
                    for j in both:
                        w=W[:,j]; y=Y[:,j]; e=y-mu[j]
                        q=relu(act(P-np.outer(e,w))@w+b[j]); loo.append(float(1-np.square(q-y).mean()/v[j]) if v[j]>0 else None)
                        q=relu(act(base+np.outer(e,w))@w+b[j]); own.append(float(1-np.square(q-y).mean()/v[j]) if v[j]>0 else None)
                    r[nm]['loo']=loo; r[nm]['own']=own
                out.append(r)
        print(f,s,round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
