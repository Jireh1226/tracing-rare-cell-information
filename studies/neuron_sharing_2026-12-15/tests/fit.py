"""CPU only. Run from the project root, creating only new checkpoints."""
import os
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import time, sys, json, hashlib, itertools, multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy import sparse
import torch
sys.path.insert(0,str(Path('scripts').resolve()))
from study_core import TiedAE, seed_all, squared_loss
out=Path(__file__).resolve().parent
old=Path('primary_resolution_2026-11-15')
lock=json.loads((old/'LOCK.json').read_text())
torch.set_num_threads(1)
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
class Hidden(TiedAE):
    def encode(self,x): return torch.relu(super().encode(x))
def run(task):
    f,s,a=task
    start=time.monotonic()
    name=f'f{f}_s{s}_d8_{a}_relu'
    folder=out/'fits'/name
    folder.mkdir(parents=True,exist_ok=False)
    orig=old/'fits'/name
    dat=Path(f'data/processed/fold_{f}')
    samp=old/'samples'/f'f{f}_s{s}.npz'
    assert sha(samp)==lock['sample_hashes'][str(samp)]
    for file in ('expression_log1p.npz','partitions.npz'):
        assert sha(dat/file)==lock['hashes'][str(dat/file)]
    samples=np.load(samp)
    rows=samples[a]
    p=np.load(dat/'partitions.npz')
    assert len(rows)==len(set(rows))==20000 and set(rows)<=set(p['train'])
    for k in ('probe','validation','test'): assert not set(rows)&set(p[k])
    assert np.array_equal(samples['low'],samples['weighted'])
    X=sparse.load_npz(dat/'expression_log1p.npz')
    x=torch.tensor(X[rows].toarray(),dtype=torch.float32)
    val=torch.tensor(X[p['validation']].toarray(),dtype=torch.float32)
    wt=torch.tensor(samples['weights'],dtype=torch.float32) if a=='weighted' else None
    seed_all(s)
    model=Hidden(2000,8,True)
    init=np.load(orig/'checkpoint_0000.npz')
    for k,v in model.named_parameters(): assert np.array_equal(init[k],v.detach().numpy())
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng=np.random.default_rng(s+70000)
    metrics={}
    for ep in range(1,101):
        order=rng.permutation(len(x))
        running=0.
        for j in range(0,len(x),512):
            ix=torch.as_tensor(order[j:j+512])
            xb=x[ix]
            opt.zero_grad(set_to_none=True)
            loss=squared_loss(model(xb),xb,None if wt is None else wt[ix])
            loss.backward()
            opt.step()
            running+=float(loss.detach())*len(xb)
        assert np.isfinite(running)
        if ep in (25,50,100):
            with torch.no_grad():
                fp=folder/f'checkpoint_{ep:04d}.npz'
                np.savez(fp,W=model.W.numpy(),b=model.b.numpy())
                mse=sum(float(squared_loss(model(xb),xb))*len(xb) for xb in val.split(512))/len(val)
                assert np.isfinite(mse)
                metrics[ep]=dict(validation=mse,online_train=running/len(x),sha=sha(fp))
    record=dict(name=name,epoch=100,arm=a,fold=f,seed=s,seconds=time.monotonic()-start,
                sample_sha=sha(samp),metrics=metrics,source=sha(Path(__file__)),design=sha(out/'design.md'))
    (folder/'receipt.json').write_text(json.dumps(record))
    return (name, round(record['seconds'],1),mse)
if __name__=='__main__':
    tasks=[(f,s,a) for s,f,a in itertools.product(range(10000,10005),range(3),['high','low','weighted'])]
    assert sha(Path('scripts/study_core.py'))==lock['hashes']['scripts/study_core.py']
    assert not torch.cuda.is_available()
    print('START',len(tasks),sha(out/'design.md'),torch.__version__,flush=True)
    with mp.get_context('fork').Pool(6) as pool:
        for r in pool.imap_unordered(run,tasks):print(*r,flush=True)
    print('DONE',flush=True)
