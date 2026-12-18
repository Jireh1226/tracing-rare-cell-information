# READ ONLY. Evaluates saved checkpoints; trains no autoencoder; writes nothing on the server (JSON goes to stdout).
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='6'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import json, hashlib, itertools, time
from math import factorial
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score as AP
t0=time.time()
NEW=Path('neuron_sharing_20261215'); OLD=Path('primary_resolution_2026-11-15')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
relu=lambda v:np.maximum(v,0)
df=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
lab,don=df.AuthorCellType.to_numpy(),df.donor_id.to_numpy()
MASKS=np.array(list(itertools.product([0,1],repeat=8)),float)
SIZE=MASKS.sum(1).astype(int)
SHW=np.array([factorial(s)*factorial(8-s-1)/factorial(8) if s<8 else 0 for s in range(9)])
def shapley(v):            # v[mask] = value with the neurons in mask intact
    idx={tuple(m.astype(int)):i for i,m in enumerate(MASKS)}; phi=np.zeros(8)
    for k in range(8):
        for i,m in enumerate(MASKS):
            if m[k]==0:
                m2=m.copy(); m2[k]=1; phi[k]+=SHW[SIZE[i]]*(v[idx[tuple(m2.astype(int))]]-v[i])
    return phi
def parts(h,V,b,y,m,gate=True):
    """single-neuron mean replacement split exactly into own displacement and residual coupling, plus joint removals"""
    f=relu if gate else (lambda v:v)
    pre=h@V+b; pred=relu(pre); res=pred-y; base=np.square(res).mean()
    own,cross=[],[]
    for k in range(8):
        d=relu(pre+(m[k]-h[:,k,None])*V[k])-pred
        own.append(np.square(d).mean()); cross.append(2*(res*d).mean())
    return base,np.array(own),np.array(cross),pre
def coalition(h,V,b,y,m):
    C=(h-m)[:,:,None]*V[None]                # n x 8 x panel
    P=np.tensordot(MASKS,C,axes=(1,1))+ (m@V+b)   # 256 x n x panel
    e=np.square(relu(P)-y).mean((1,2)); return e      # error with neurons in mask intact, others at mean
def share(d): d=np.maximum(d,0); return d/d.sum()
def S(a,b): return float(np.minimum(share(a),share(b)).sum())
out=dict(fits=[],folds=[])
rng=np.random.default_rng(0)
for f in range(3):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text())
    X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64)
    part=np.load(d/'partitions.npz'); mean_x=np.load(d/'training_reference_mean.npy').astype(float)
    tr=part['train']; te=part['test']; pr=part['probe']; va=part['validation']
    cols=[np.array(man['panel_local'][k]) for k in ['cDC2','Pre-cDC']]; both=np.concatenate(cols)
    t2=te[np.isin(lab[te],['cDC2','Pre-cDC'])]; x2=X[t2].toarray(); y2=lab[t2]=='cDC2'
    sub=np.sort(rng.permutation(te)[:1500]); xs=X[sub].toarray()
    xp=X[pr].toarray(); pc=lab[pr]=='cDC2'; pp=lab[pr]=='Pre-cDC'
    Xte=X[te]; yte=lab[te]=='cDC2'; dte=don[te]
    tm=[np.asarray(X[tr[lab[tr]==k]].mean(0)).ravel() for k in ['cDC2','Pre-cDC']]     # type means from training donors
    # what rarity does to the marker genes themselves
    info=dict(fold=f,genes=[[g['symbol'] for g in man['panels'][k]['genes']] for k in ['cDC2','Pre-cDC']],samples=[])
    types,counts=np.unique(lab[tr],return_counts=True)
    mu_t=np.stack([np.asarray(X[tr[lab[tr]==t]].mean(0)).ravel() for t in types])
    for k,nm in enumerate(['cDC2','Pre-cDC']):
        order=np.argsort(-mu_t[:,cols[k]].mean(1)); info['types_'+nm]=[(str(types[i]),int(counts[i]),round(float(mu_t[i,cols[k]].mean()),3)) for i in order[:8]]
        own=list(types).index(nm); info['n_types_gene_higher_'+nm]=[int((mu_t[:,j]>mu_t[own,j]).sum()) for j in cols[k]]
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low']:
            r=sam[a]; M=X[r]; L=lab[r]
            on=np.asarray((M[:,cols[0]]>0).mean(0)).ravel(); mass=np.asarray(M[:,cols[0]].sum(0)).ravel(); cm=np.asarray(M[L=='cDC2'][:,cols[0]].sum(0)).ravel()
            dev=M[:,cols[0]].toarray()-np.asarray(M[:,cols[0]].mean(0)).ravel(); tv=np.square(dev).sum(0); cv=np.square(dev[L=='cDC2']).sum(0)
            info['samples'].append(dict(seed=s,arm=a,n_pre=int((L=='Pre-cDC').sum()),n_cdc2=int((L=='cDC2').sum()),p_on=on.tolist(),mass_share=(cm/mass).tolist(),var_share=(cv/tv).tolist()))
    # classifier on original measurements, scored on every test cell type
    sc=StandardScaler().fit(xp); cl=LogisticRegression(C=1.,max_iter=4000,tol=1e-7).fit(sc.transform(xp),pc)
    w0=cl.coef_[0]/sc.scale_; s0=np.asarray(Xte@w0).ravel(); info['ap_all_expression']={str(v):float(AP(yte[dte==v],s0[dte==v])) for v in man['test_donors']}
    info['prev_all']={str(v):float(yte[dte==v].mean()) for v in man['test_donors']}
    out['folds'].append(info)
    libp=x2.sum(1)
    for s in range(10000,10005):
        sam=np.load(OLD/'samples'/f'f{f}_s{s}.npz')
        for a in ['high','low','weighted']:
            rows=sam[a]; wt=sam['weights'] if a=='weighted' else np.ones(len(rows)); Xs=X[rows]
            name=f'f{f}_s{s}_d8_{a}_relu'
            mu=Xs.T@wt/len(rows); cov=(Xs.T@Xs.multiply(wt[:,None]).tocsr()).toarray()/len(rows)-np.outer(mu,mu)
            _,Vp=eigh(cov,subset_by_index=[1992,1999])
            pca_rec=lambda v:mu+((v-mu)@Vp)@Vp.T
            for model in ['hidden','original']:
                fp=(NEW if model=='hidden' else OLD)/'fits'/name/'checkpoint_0100.npz'; par=np.load(fp)
                W,b=par['W'].astype(float),par['b'].astype(float)
                enc=(lambda v:relu(np.asarray(v@W.T))) if model=='hidden' else (lambda v:np.asarray(v@W.T))
                raw=lambda v:np.asarray(v@W.T)
                hs=enc(Xs); m=hs.mean(0); hp=enc(xp); h2=enc(x2); hsub=enc(xs)
                lead=[int((sum(parts(hp[g],W[:,c],b[c],xp[g][:,c],m)[1:3])).clip(0).argmax()) for g,c in zip([pc,pp],cols)]
                rec=dict(model=model,fold=f,seed=s,arm=a,fit=sha(fp),lead=lead,donors=[])
                # total reconstruction on 1500 random test cells of all types, all genes
                full=lambda h_,W_=W:relu(h_@W_+b)
                tot=float(np.square(full(hsub)-xs).mean()); rec['mse_all']=tot; rec['mse_all_pca']=float(np.square(pca_rec(xs)-xs).mean())
                rec['on_all']=(hsub>0).mean(0).tolist()
                # classifier, every test cell type
                sc=StandardScaler().fit(hp); cl=LogisticRegression(C=1.,max_iter=4000,tol=1e-7).fit(sc.transform(hp),pc); hall=enc(Xte); sall=cl.decision_function(sc.transform(hall))
                rec['coef']=cl.coef_[0].tolist()
                zp=(xp@Vp); sc2=StandardScaler().fit(zp); cl2=LogisticRegression(C=1.,max_iter=4000,tol=1e-7).fit(sc2.transform(zp),pc); spca=cl2.decision_function(sc2.transform(np.asarray(Xte@Vp)))
                masks=[don[t2]==v for v in man['test_donors']]
                for v,mk in zip(man['test_donors'],masks):
                    D=dict(donor=str(v),g=[]); sel=dte==v
                    D['ap_all']=float(AP(yte[sel],sall[sel])); D['ap_all_pca']=float(AP(yte[sel],spca[sel]))
                    xx=x2[mk]; pool=np.square(xx[:,both]-xx[:,both].mean(0)).sum(); D['pool_skill']=float(1-np.square(full(h2[mk])[:,both]-xx[:,both]).sum()/pool); D['pool_skill_pca']=float(1-np.square(pca_rec(xx)[:,both]-xx[:,both]).sum()/pool)
                    grp=[mk&y2,mk&~y2]
                    for gi,(g,c) in enumerate(zip(grp,cols)):
                        y=x2[g][:,c]; V=W[:,c]; h=h2[g]; base,own,cross,pre=parts(h,V,b[c],y,m); ref=float(np.square(mean_x[c]-y).mean())
                        e=coalition(h,V,b[c],y,m); phi=shapley(-e)
                        # swap in activations from random cells: other population of the same donor, and the same population
                        oth=h2[grp[1-gi]]; sw=[];sm=[]
                        for rep in range(8):
                            io=rng.integers(len(oth),size=len(h)); isame=rng.permutation(len(h))
                            sw.append([np.square(relu(pre+(oth[io,k]-h[:,k])[:,None]*V[k])-y).mean()-base for k in range(8)])
                            sm.append([np.square(relu(pre+(h[isame,k]-h[:,k])[:,None]*V[k])-y).mean()-base for k in range(8)])
                        tmc=tm[gi][c]; within=np.square(y-y.mean(0)).mean()
                        Vo=np.delete(np.arange(8),lead[gi]); preL=pre+(m[lead[gi]]-h[:,lead[gi],None])*V[lead[gi]]; preR=pre+((m[Vo]-h[:,Vo])@V[Vo])
                        D['g'].append(dict(n=int(g.sum()),intact=float(base),ref=ref,own=own.tolist(),cross=cross.tolist(),allmean=float(e[0]),phi=phi.tolist(),
                            swap=np.mean(sw,0).tolist(),same=np.mean(sm,0).tolist(),typemean=float(np.square(tmc-y).mean()),within=float(within),pca=float(np.square(pca_rec(x2[g])[:,c]-y).mean()),
                            bias=(relu(pre)-y).mean(0).tolist(),leader_only_removed=float(np.square(relu(preL)-y).mean()-base),others_removed=float(np.square(relu(preR)-y).mean()-base),
                            lib=[float(np.corrcoef(h[:,k],libp[g])[0,1]) if h[:,k].std()>0 else 0. for k in range(8)],shift=((h.mean(0)-m)).tolist(),vnorm=np.linalg.norm(V,axis=1).tolist()))
                    rec['donors'].append(D)
                # ---- how fixed are the axes? rotate pairs of neurons
                if True:
                    def sharing(hh,WW,mm):
                        r=[]
                        for mk in masks:
                            q=[]
                            for g,c in zip([mk&y2,mk&~y2],cols):
                                _,o,cr,_=parts(hh[g],WW[:,c],b[c],x2[g][:,c],mm); q.append(o+cr)
                            r.append(S(*q))
                        return float(np.mean(r))
                    base_s=sharing(h2,W,m); rec['S']=base_s
                    z2,zs,zsub=raw(x2),raw(Xs),raw(xs); act=(lambda v:relu(v)) if model=='hidden' else (lambda v:v)
                    P0=full(hsub); pre0=hsub@W+b; y0=h2@W[:,both]
                    res=[]
                    pairs=[tuple(lead)] if lead[0]!=lead[1] else []
                    for (i,j) in pairs:
                        for th in np.arange(-90,91,5):
                            if th==0: continue
                            c_,s_=np.cos(np.radians(th)),np.sin(np.radians(th)); W2=W.copy(); W2[i]=c_*W[i]+s_*W[j]; W2[j]=-s_*W[i]+c_*W[j]
                            def rot(z):
                                z=z.copy(); zi=c_*z[:,i]+s_*z[:,j]; zj=-s_*z[:,i]+c_*z[:,j]; z[:,i]=zi; z[:,j]=zj; return act(z)
                            hr=rot(zsub); delta=hr[:,[i,j]]@W2[[i,j]]-hsub[:,[i,j]]@W[[i,j]]
                            mse=float(np.square(relu(pre0+delta)-xs).mean()); hr2=rot(z2); dd=hr2[:,[i,j]]@W2[np.ix_([i,j],both)]-h2[:,[i,j]]@W[np.ix_([i,j],both)]
                            res.append([int(i),int(j),int(th),mse/tot-1,float(np.abs(dd).max()),float(np.sqrt(np.square(dd).mean())),sharing(hr2,W2,rot(zs).mean(0))])
                    rec['rot']=res
                    if model=='original':     # any rotation leaves this model unchanged
                        ss=[]
                        for q in range(60):
                            Q,_=np.linalg.qr(rng.normal(size=(8,8))); ss.append(sharing(h2@Q.T,Q@W,Q@m))
                        rec['S_random_axes']=ss
                out['fits'].append(rec)
        print(f,s,round(time.time()-t0),'s',file=sys.stderr,flush=True)
json.dump(out,sys.stdout)
