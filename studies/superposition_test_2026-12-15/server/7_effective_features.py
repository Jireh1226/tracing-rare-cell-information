# Test 2 in PLAN_PUBLISHED.md: the measure of superposition in Bereska et al. (Transactions on Machine Learning Research, December 2025).
# Sparse autoencoder: z = relu(Wx + b), x' = W'z, loss |x - x'|^2 + 0.1 |z|_1, Adam 0.001, batches of 128, up to 800 epochs, early stopping with patience 50.
# p_i = share of total activation of feature i, F = exp(entropy of p), psi = F / N. WHAT=toy repeats the authors' own check first. Writes nothing on the server.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, time, multiprocessing as mp, numpy as np, torch
from pathlib import Path
torch.set_num_threads(1); WHAT=os.environ.get('WHAT','toy'); QUICK=os.environ.get('QUICK')=='1'; g={}
def effective(p): p=p/p.sum(-1,keepdims=True); return np.exp(-np.where(p>0,p*np.log(np.where(p>0,p,1)),0).sum(-1))
def sae(X,size,l1,seed,epochs=800,patience=50,batch=128):
    "X: models x samples x neurons. One autoencoder per model, trained side by side. Returns effective features, features in use and share of variance rebuilt."
    X=torch.tensor(X,dtype=torch.float32); m,n,d=X.shape; gen=torch.Generator().manual_seed(seed); lim=1/d**.5; W=((torch.rand(m,size,d,generator=gen)*2-1)*lim).requires_grad_(); b=((torch.rand(m,1,size,generator=gen)*2-1)*lim).requires_grad_(); opt=torch.optim.Adam([W,b],lr=.001); best=torch.full((m,),float('inf')); keep=[W.detach().clone(),b.detach().clone()]; bad=torch.zeros(m,dtype=torch.long); done=torch.zeros(m,dtype=torch.bool); stop=torch.zeros(m,dtype=torch.long)
    for ep in range(3 if QUICK else epochs):
        o=torch.randperm(n,generator=gen); tot=torch.zeros(m)
        for j in range(0,n,batch):
            x=X[:,o[j:j+batch]]; z=torch.relu(x@W.transpose(1,2)+b); l=((x-z@W)**2).sum(-1).mean(1)+l1*z.sum(-1).mean(1); opt.zero_grad(set_to_none=True); l.sum().backward(); opt.step(); tot+=l.detach()*x.shape[1]
        tot/=n; better=(tot<best-1e-6*best.abs().clamp(max=1e9))&~done; best=torch.where(better,tot,best); bad=torch.where(better,0,bad+1)
        with torch.no_grad(): keep[0][better]=W[better]; keep[1][better]=b[better]
        stop[~done]=ep+1; done|=bad>=patience
        if done.all(): break
    with torch.no_grad():
        z=torch.relu(X@keep[0].transpose(1,2)+keep[1]); s=z.sum(1).double().numpy(); r=1-((X-z@keep[0])**2).sum((1,2))/((X-X.mean(1,keepdim=True))**2).sum((1,2)); return effective(s),(z>0).any(1).sum(1).numpy(),r.numpy(),stop.numpy()
def toy_job(a):
    k,seeds=a; S=np.linspace(.001,.999,100)[k]; m=len(S); torch.manual_seed(k[0]); lim=1/20**.5; W=((torch.rand(m,5,20)*2-1)*lim).requires_grad_(); b=torch.zeros(m,1,20,requires_grad=True); imp=torch.tensor(.7**np.arange(20),dtype=torch.float32); opt=torch.optim.Adam([W,b],lr=.001); sp=torch.tensor(S,dtype=torch.float32)[:,None,None]
    draw=lambda n: torch.rand(m,n,20)*(torch.rand(m,n,20)>=sp)
    for _ in range(50 if QUICK else 20000): f=draw(1024); l=(imp*(f-torch.relu(f@W.transpose(1,2)@W+b))**2).sum(-1).mean(1).sum(); opt.zero_grad(set_to_none=True); l.backward(); opt.step()
    with torch.no_grad(): X=(draw(10000)@W.transpose(1,2)).numpy()
    w=W.detach().numpy().astype(float); L=np.linalg.norm(w,axis=1); R=[sae(X,40,.1,s) for s in range(seeds)]
    return [dict(sparsity=float(S[i]),frobenius=float(np.square(w[i]).sum()/5),weights_l1=float(effective(np.abs(w[i]).sum(0))/5),weights_norm=float(effective(L[i])/5),psi=[float(r[0][i]/5) for r in R],rebuilt=[float(r[2][i]) for r in R],activation_scale=float(np.square(X[i]).sum(1).mean())) for i in range(m)]
def marrow_job(a):
    names,size,l1,scaling,seed=a; H=np.stack([g['H'][k] for k in names]).astype(np.float64)
    if scaling=='centered': H=H-H.mean(1,keepdims=True); H=H/np.sqrt(np.square(H).sum(2).mean(1))[:,None,None]
    F,used,r,ep=sae(H,size,l1,seed); return [dict(zip(['model','fold','seed','arm'],k),size=size,l1=l1,scaling=scaling,sae_seed=seed,psi=float(F[i]/8),used=int(used[i]),rebuilt=float(r[i]),epochs=int(ep[i]),activation_scale=float(np.square(H[i]).sum(1).mean())) for i,k in enumerate(names)]
if __name__=='__main__':
    t0=time.time(); N=int(os.environ.get('N','24'))
    if WHAT=='toy':
        with mp.get_context('fork').Pool(N) as pool: out=[x for r in pool.map(toy_job,[(k,3) for k in np.array_split(np.arange(100),N)],chunksize=1) for x in r]
        json.dump(out,sys.stdout); sys.exit()
    from scipy import sparse
    from scipy.linalg import eigh
    OLD,OUT=Path('primary_resolution_2026-11-15'),Path('superposition_test_20261215/fits'); ARMS=['high','low','weighted']; g['H']={}
    for f in ([0] if QUICK else range(3)):
        d=Path(f'data/processed/fold_{f}'); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); te=np.load(d/'partitions.npz')['test']; E=X[np.sort(np.random.default_rng(60+f).permutation(te)[:10000])]
        for s in range(10000,10040):
            for a in ARMS: g['H']['study',f,s,a]=np.asarray(E@np.load(OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'selected.npz')['W'].astype(float).T)
        for s in range(10000,10005):
            z=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
            for a in ARMS:
                g['H']['linear_output',f,s,a]=np.asarray(E@np.load(OUT/f'f{f}_s{s}_{a}_linear_output.npz')['W'].astype(float).T); Y=X[z[a]].toarray(); w=z['weights'].astype(float) if a=='weighted' else np.ones(len(Y)); w=w/w.sum(); Z=(Y-w@Y)*np.sqrt(w)[:,None]; g['H']['pca',f,s,a]=np.asarray(E@eigh(Z.T@Z,subset_by_index=[1992,1999])[1])
        print('fold',f,'activations ready',round(time.time()-t0),'s',file=sys.stderr,flush=True)
    keys=list(g['H']); main=[keys[i::12] for i in range(12)]; five=[k for k in keys if k[2]<10005 and k[3]=='high']
    jobs=[(q,32,.1,sc,s) for sc in ['centered','as_is'] for s in range(3) for q in main]+[(five,size,l1,'centered',0) for size in [16,32,64,128] for l1 in [.01,.1,1.]]
    if QUICK: jobs=[(main[0][:6],32,.1,'centered',0),(main[0][:6],32,.1,'as_is',0),(five,64,.1,'centered',0)]
    with mp.get_context('fork').Pool(min(N,len(jobs))) as pool:
        out=[]
        for r in pool.imap_unordered(marrow_job,jobs,chunksize=1): out+=r; print(len(out),'done',round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
