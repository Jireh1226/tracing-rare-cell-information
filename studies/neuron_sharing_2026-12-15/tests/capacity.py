"""A rank-eight reconstruction benchmark. Uses test information only to calculate
an unattainably favorable linear reference, never to fit the evaluated networks.
"""
import os,hashlib,json
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import numpy as np, torch
from scipy import sparse
import pandas as pd
torch.set_num_threads(1)
out=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def measure(x,y):
    x,y=x.astype(float),y.astype(float)
    c=x-x.mean(0)
    total=np.sum(c*c)
    eig=np.linalg.eigvalsh(c.T@c)
    best=eig[-8:].sum()/total
    got=1-((x-y)**2).sum()/total
    return dict(skill=got,linear_limit=best,margin=got-best)
def artificial(seed,n):
    # 24 observed features. Each latent source copied once or three times.
    gen=np.random.default_rng(seed+91)
    x=gen.uniform(size=(40000,n))*(gen.random((40000,n))<.03)
    x=np.repeat(x,24//n,axis=1)
    train,test=x[:20000],x[20000:]
    torch.manual_seed(seed)
    W=torch.nn.Parameter(torch.randn(8,24)/np.sqrt(24))
    b=torch.nn.Parameter(torch.zeros(24))
    opt=torch.optim.Adam([W,b],lr=.001)
    train=torch.tensor(train,dtype=torch.float32)
    order=np.random.default_rng(seed+70000)
    for _ in range(100):
        idx=order.permutation(len(train))
        for k in range(0,len(train),512):
            z=train[idx[k:k+512]]
            y=torch.relu(torch.relu(z@W.T)@W+b)
            opt.zero_grad(set_to_none=True)
            ((y-z)**2).mean().backward()
            opt.step()
    w=W.detach().numpy().astype(float)
    pre=np.maximum(test@w.T,0)@w+b.detach().numpy()
    pred=np.maximum(pre,0)
    # Compute each output's skill and each group's dependence on individual units.
    skills=1-np.mean((pred-test)**2,0)/test.var(0)
    ref=np.maximum(train.numpy()@w.T,0).mean(0)
    h=np.maximum(test@w.T,0)
    effects=[]
    for j in range(8):
        after=np.maximum(pre+(ref[j]-h[:,j,None])*w[j],0)
        effects.append(((after-test)**2-(pred-test)**2).mean(0))
    eff=np.maximum(np.array(effects).T,0)
    norm=eff.sum(1)
    shares=eff/np.maximum(norm[:,None],1e-20)
    # For duplicated sources, adjacent measurements encode the same draw.
    a,b2=np.arange(0,24,3),np.arange(1,24,3)
    use=(norm[a]>0)&(norm[b2]>0)
    overlap=np.minimum(shares[a],shares[b2]).sum(1)
    return dict(seed=seed,sources=n,**measure(test,pred),overlap=float(overlap[use].mean()) if use.any() else None,
                ndefined=int(use.sum()),skills=skills.tolist(),n_above_half=int((skills>.5).sum()))
def cohort():
    labels=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    rows=[]
    for f in range(3):
        folder=Path('data/processed')/f'fold_{f}'
        test=np.load(folder/'partitions.npz')['test']
        test=test[np.isin(labels.AuthorCellType.to_numpy()[test],['cDC2','Pre-cDC'])]
        m=json.loads((folder/'manifest.json').read_text())
        genes=m['panel_local']['cDC2']+m['panel_local']['Pre-cDC']
        x=sparse.load_npz(folder/'expression_log1p.npz')[test].toarray().astype(float)
        assert len(set(genes))==40
        for seed in range(10000,10005):
            for a in ['high','low','weighted']:
                model=out/'fits'/f'f{f}_s{seed}_d8_{a}_relu'/'checkpoint_0100.npz'
                p=np.load(model)
                w=p['W'].astype(float)
                y=np.maximum(np.maximum(x@w.T,0)@w[:,genes]+p['b'][genes],0)
                for i,don in enumerate(m['test_donors']):
                    sub=labels.donor_id.to_numpy()[test]==don
                    rows.append(dict(seed=seed,fold=f,arm=a,donor=(f*3+i if f<2 else 5+i),fit=sha(model),
                                     **measure(x[sub][:,genes],y[sub])))
    return rows
if __name__=='__main__':
    syn=[]
    for seed in range(10000,10005):
        for n in [8,24]:
            s=artificial(seed,n)
            syn.append(s)
            print(seed,n,s['skill'],s['linear_limit'],flush=True)
    (out/'capacity.json').write_text(json.dumps(dict(code=sha(Path(__file__)),artificial=syn,observed=cohort()),allow_nan=False))
