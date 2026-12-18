# Question 9a. Saved marrow networks. Programs, decorrelation and linear readouts come from training donors; test donors are only scored.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import importlib.util, json, multiprocessing as mp, numpy as np, pandas as pd
from pathlib import Path
spec=importlib.util.spec_from_file_location('marrow','superposition_test_20261215/3_marrow.py'); M=importlib.util.module_from_spec(spec); sys.modules['marrow']=M; spec.loader.exec_module(M); g=M.g; c={}
def r2(a,b): a,b=a-a.mean(0),b-b.mean(0); return (a*b).sum(0)**2/np.maximum((a*a).sum(0)*(b*b).sum(0),1e-30)
def outside(p,y): return 1-((p-y)**2).sum(0)/((y-y.mean(0))**2).sum(0)
def job(p):
    _,s,_,arm,_=p.name.split('_'); z=np.load(p/'selected.npz'); W,b=z['W'].astype(float),z['b'].astype(float); one=lambda h:np.c_[np.ones(len(h)),h]; hT,hE=c['T']@W.T,c['E']@W.T
    B=np.linalg.lstsq(one(hT),c['ST'],rcond=None)[0]; lin=one(hE)@B; dT,dE=[(M.relu(h@W+b)-g['m'])@g['U'] for h in (hT,hE)]; sl=((dT-dT.mean(0))*(c['ST']-c['ST'].mean(0))).sum(0)/np.maximum(((dT-dT.mean(0))**2).sum(0),1e-30); cal=c['ST'].mean(0)+(dE-dT.mean(0))*sl
    return dict(fold=g['f'],seed=int(s[1:]),arm=arm,linear=r2(lin,c['SE']).tolist(),decoder=r2(dE,c['SE']).tolist(),linear_outside=outside(lin,c['SE']).tolist(),decoder_outside=outside(cal,c['SE']).tolist())
if __name__=='__main__':
    obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy(); out=[]
    for f in range(3):
        M.setup(f,lab,don); te=np.load(f'data/processed/fold_{f}/partitions.npz')['test']; e=np.sort(np.random.default_rng(5+f).permutation(te)[:6000]); t=np.sort(np.random.default_rng(50+f).permutation(g['tr'])[:20000]); assert not set(don[e])&set(don[t]); c.update(T=g['X'][t].toarray(),E=g['X'][e].toarray()); c.update(ST=(c['T']-g['m'])@g['U'],SE=(c['E']-g['m'])@g['U']); top=[]
        for k in range(20): q=pd.Series(c['ST'][:,k]).groupby(lab[t]).agg(['mean','size']); top.append(q[q['size']>=20]['mean'].idxmax())
        R=np.corrcoef(c['SE'].T); out.append(dict(fold=f,top=top,largest_test_correlation=float(np.abs(R-np.eye(20)).max()),training_correlation=float(np.abs(np.corrcoef(c['ST'].T)-np.eye(20)).max())))
        with mp.get_context('fork').Pool(16) as pool: out+=pool.map(job,[p for p in sorted((M.OLD/'fits').glob(f'f{f}_s*_d8_*_relu')) if (p/'selected.npz').exists()],chunksize=1)
        print('fold',f,len(out),file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
