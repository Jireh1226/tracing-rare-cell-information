# Question 4. The model with a ReLU in its hidden layer, trained and scored as in neuron_sharing_20261215, with 200 new seeds. New cells and new starting weights for each seed.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, time, multiprocessing as mp, numpy as np, pandas as pd, torch
from pathlib import Path
from scipy import sparse
sys.path[:0]=[str(Path('scripts').resolve()),str(Path('open_questions_20261215').resolve())]; import fast
from study_core import TiedAE, seed_all, squared_loss, paired_draws, restored_weights
torch.set_num_threads(1); relu=lambda v:np.maximum(v,0); D={}; ARMS=['high','low','weighted']; CHECK=os.environ.get('CHECK')=='1'; SEEDS=range(10000,10005) if CHECK else range(20000,20200)
class Hidden(TiedAE):
    def encode(self,x): return torch.relu(super().encode(x))
def share(x): x=relu(x); return x/x.sum() if x.sum()>0 else x*np.nan
def job(a):
    f,s,arm=a; d=D[f]; dr=paired_draws(d['train'],D['don'],D['lab'],20000,s+1000*f); rows=dr['high' if arm=='high' else 'low']; X=d['X'][rows].toarray(); w=restored_weights(D['lab'][rows]=='cDC2') if arm=='weighted' else None; assert (D['lab'][rows]=='cDC2').sum()==(1000 if arm=='high' else 100)
    seed_all(s); m=Hidden(2000,8,True); W,b=fast.train(X,m.W.detach().numpy(),m.b.detach().numpy(),s,100,wt=w,hidden=True); W,b=W.astype(float),b.astype(float); h=lambda v:relu(v@W.T); mean=h(X.astype(float)).mean(0); H=h(d['test']); out=[]
    for k in d['masks']:
        dam=[]
        for which,cols in zip((k&d['pos'],k&~d['pos']),d['panels']): y=d['test'][which][:,cols]; pre=H[which]@W[:,cols]+b[cols]; base=((relu(pre)-y)**2).mean(); dam.append(np.array([((relu(pre+(mean[u]-H[which][:,u,None])*W[u,cols])-y)**2).mean()-base for u in range(8)]))
        out.append(float(np.minimum(share(dam[0]),share(dam[1])).sum()))
    return dict(fold=f,seed=s,arm=arm,sharing=out)
if __name__=='__main__':
    t0=time.time(); obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy(); D.update(lab=lab,don=don)
    for f in range(3):
        p=Path(f'data/processed/fold_{f}'); man=json.loads((p/'manifest.json').read_text()); X=sparse.load_npz(p/'expression_log1p.npz').tocsr(); parts=np.load(p/'partitions.npz'); te=parts['test']; te=te[np.isin(lab[te],['cDC2','Pre-cDC'])]; D[f]=dict(X=X,train=parts['train'],test=X[te].toarray().astype(float),pos=lab[te]=='cDC2',masks=[don[te]==v for v in man['test_donors']],panels=[man['panel_local'][k] for k in ['cDC2','Pre-cDC']])
    jobs=[(f,s,a) for s in SEEDS for f in range(3) for a in ARMS]; out=[]
    with mp.get_context('fork').Pool(45 if CHECK else 64) as pool:
        for r in pool.imap_unordered(job,jobs,chunksize=1):
            out.append(r)
            if len(out)%150==0: print(len(out),'of',len(jobs),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
