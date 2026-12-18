# Question 6. fit() is the original loop; fast_classifier.py does the same for all settings at once. WITHOUT=1 leaves out the rare cells the encoder was fitted on.
# Saved blood encoders stay fixed. The 64-unit classifier is refitted over a wide range of settings; validation donors choose.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, time, itertools, multiprocessing as mp, numpy as np, torch
from pathlib import Path
from scipy import sparse
from sklearn.metrics import average_precision_score as AP, log_loss
from torch import nn
torch.set_num_threads(1); QUICK=os.environ.get('QUICK')=='1'; root=Path('reproduction_20261118/output/hao'); meta=dict(np.load(root/'metadata.npz')); lab,don=meta['celltype.l2'],meta['donor']; ci={c:i for i,c in enumerate(meta['cell_id'])}; gi={g:i for i,g in enumerate(meta['gene_id'])}
sys.path.insert(0,str(Path('open_questions_20261215').resolve())); import fast_classifier
X=None; GRID=list(itertools.product([.0003,.001,.003,.01],[0,1e-5,1e-4,1e-3,1e-2,1e-1],[False,True])); GRID=GRID[:3] if QUICK else GRID
class Net(nn.Module):
    def __init__(self,direct): super().__init__(); self.a=nn.Linear(50,64); self.b=nn.Linear(64,1); self.c=nn.Linear(50,1,bias=False) if direct else None
    def forward(self,x): y=self.b(torch.relu(self.a(x))); return y if self.c is None else y+self.c(x)
def fit(x,y,xv,yv,dv,xt,lr,pen,direct,seed):
    torch.manual_seed(seed); m=Net(direct); opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=0); rng=np.random.default_rng(seed); best,keep,bad=np.inf,None,0; x,xv,xt=[torch.tensor(q,dtype=torch.float32) for q in (x,xv,xt)]; y=torch.tensor(y[:,None],dtype=torch.float32)
    for ep in range(2 if QUICK else 80):
        o=rng.permutation(len(x))
        for j in range(0,len(x),1024): ix=torch.as_tensor(o[j:j+1024]); opt.zero_grad(set_to_none=True); loss=nn.functional.binary_cross_entropy_with_logits(m(x[ix]),y[ix])+pen*sum((p**2).sum() for n,p in m.named_parameters() if 'weight' in n); loss.backward(); opt.step()
        with torch.no_grad(): pv=torch.sigmoid(m(xv)).numpy().ravel().astype(float)
        l=np.mean([log_loss(yv[dv==d],pv[dv==d],labels=[0,1]) for d in np.unique(dv)])
        if l<best-1e-6: best,bad=l,0; keep={k:q.clone() for k,q in m.state_dict().items()}
        else: bad+=1
        if bad>=10: break
    m.load_state_dict(keep)
    with torch.no_grad(): return torch.sigmoid(m(xv)).numpy().ravel().astype(float),torch.sigmoid(m(xt)).numpy().ravel().astype(float)
def job(a):
    f,s,arm,drop=a; folder=root/'rarity_mechanism'/f'fold{f}'; sp=np.load(folder/'split.npz'); genes=np.array([gi[g] for g in sp['genes']]); W=torch.load(folder/f'relu_{s}_{arm}'/'selected.pt',weights_only=True,map_location='cpu')['W'].numpy(); tr,va,te=[np.array([ci[c] for c in sp[k+'_cells']]) for k in ['training','validation','test']]; z=[np.asarray(X[r][:,genes]@W.T) for r in (tr,va,te)]; sc=np.load(folder/f'relu_{s}_{arm}'/'scale.npz'); assert sc['variable'].all(); z=[(q-sc['mean'])/sc['scale'] for q in z]; y,yv,yt=[(lab[r]=='gdT').astype(int) for r in (tr,va,te)]; use=np.ones(len(tr),bool)
    if drop: use=~(np.isin(meta['cell_id'][tr],np.load(folder/f'sample_{s}_{arm}.npz')['cell_id'])&(y==1))
    donors=np.unique(don[te]); test=lambda p:[float(AP(yt[don[te]==d],p[don[te]==d])) for d in donors]; rec=[]
    R=[fast_classifier.fit_all(z[0][use],y[use],z[1],yv,don[va],z[2],GRID,100*s+k) for k in range(3)]
    for i,(lr,pen,direct) in enumerate(GRID):
        pv,pt=[np.mean([q[n][:,i] for q in R],0) for n in (0,1)]; rec.append(dict(lr=lr,penalty=pen,direct=direct,validation_loss=float(np.mean([log_loss(yv[don[va]==d],pv[don[va]==d],labels=[0,1]) for d in np.unique(don[va])])),validation_ap=float(np.mean([AP(yv[don[va]==d],pv[don[va]==d]) for d in np.unique(don[va])])),test=test(pt)))
    old={k:test(np.load(folder/f'relu_{s}_{arm}'/f'predictions_gdT_{k}.npz')['p'].ravel()) for k in ['logistic','MLP']}
    return dict(fold=f,seed=s,arm=arm,without_fitted=drop,donors=[str(d) for d in donors],settings=rec,saved=old)
if __name__=='__main__':
    t0=time.time(); X=sparse.load_npz(root/'log_tcells.npz').tocsr(); print('blood matrix ready',round(time.time()-t0),'s',file=sys.stderr,flush=True); jobs=[(f,s,a,d) for d in [os.environ.get('WITHOUT')=='1'] for f in range(4) for s in range(3) for a in ['weighted','low','high']]; jobs=jobs[:2] if QUICK else jobs; out=[]
    with mp.get_context('fork').Pool(2 if QUICK else int(os.environ.get("N","36"))) as pool:
        for r in pool.imap_unordered(job,jobs,chunksize=1): out.append(r); print(len(out),'of',len(jobs),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
