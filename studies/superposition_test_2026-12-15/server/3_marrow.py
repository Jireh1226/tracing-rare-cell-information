# The tests in PLAN.md. Reads the study's data and saved networks. Writes only new networks, into superposition_test_20261215/fits.
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP
QUICK=os.environ.get('QUICK')=='1'; OLD,NEW,OUT=Path('primary_resolution_2026-11-15'),Path('neuron_sharing_20261215'),Path('superposition_test_20261215'); ARMS=['high','low','weighted']; SEEDS=[10000] if QUICK else range(10000,10005); EPOCHS=1 if QUICK else 100
same=lambda v:v; g={}
def shuffle(S,r,q=1): return S.mean(0)+sum(np.stack([S[r.permutation(len(S)),k] for k in range(S.shape[1])],1)-S.mean(0) for _ in range(q))/np.sqrt(q)
def arrange(X,S,name,seed):
    "Cells with their program scores rearranged. Everything outside the programs stays as it was in each cell."
    r=np.random.default_rng(seed); kind,_,floor=name.partition('_')
    if kind=='natural': return X,S
    new=r.normal(size=S.shape)*S.std(0)+S.mean(0) if kind=='dense' else shuffle(S,r,int(kind[1:]) if kind[0]=='q' else 1); Y=X+(new-S)@g['A'].T; return (relu(Y) if floor else Y),new
NAMES=['natural','shuffled','shuffled_floored','q2','q4','q8','q16','dense','dense_floored']
def setup(f,lab,don):
    d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); parts=np.load(d/'partitions.npz'); te,tr,pr=parts['test'],parts['train'],parts['probe']
    sub=np.sort(np.random.default_rng(5+f).permutation(te)[:6000]); XA=X[sub].toarray(); T=X[np.sort(np.random.default_rng(50+f).permutation(tr)[:20000])].toarray(); m=T.mean(0); Z=T-m; val,V=eigh(Z.T@Z/len(Z),subset_by_index=[2000-30,1999]); val,V=val[::-1],V[:,::-1]
    ica=FastICA(n_components=K,whiten=False,random_state=0,max_iter=2000,tol=1e-5); S=ica.fit_transform(Z@V[:,:K]/np.sqrt(val[:K])); R=ica.components_.T; sd=S.std(0); sk=np.sign(((S/sd)**3).mean(0)); U=(V[:,:K]/np.sqrt(val[:K]))@R/sd*sk; A=(V[:,:K]*np.sqrt(val[:K]))@np.linalg.pinv(R).T*sd*sk
    F,_=white((XA-m)@U); top=[]
    for k in range(K): t=pd.Series(F[:,k]).groupby(lab[sub]).agg(['mean','size']); top.append(t[t['size']>=20]['mean'].idxmax())
    g.update(f=f,X=X,m=m,U=U,A=A,tr=tr,X5=X[pr].toarray(),y5=lab[pr]=='cDC2',XT=X[te].toarray().astype(np.float32),yt=lab[te]=='cDC2',dt=don[te],donors=list(man['test_donors'])); SE=(XA-m)@U; g['test']={n:arrange(XA,SE,n,1000+f) for n in NAMES}
    neg=g['test']['shuffled'][0]; return dict(model='programs',fold=f,top=top,on_share=[float((SE[:,k]>2).mean()) for k in range(K)],kurtosis=[float(((SE[:,k]-SE[:,k].mean())**4).mean()/SE[:,k].var()**2-3) for k in range(K)],negative_share_of_values=float((neg<0).mean()),negative_share_of_square=float(np.square(np.minimum(neg,0)).sum()/np.square(neg-m).sum()))
def ap(z5,zt):
    mu5,s5=z5.mean(0),z5.std(0); s5=np.where(s5>1e-9,s5,np.inf); c=LogisticRegression(C=1.,max_iter=4000,tol=1e-6).fit((z5-mu5)/s5,g['y5']); s=zt@(c.coef_[0]/s5).astype(zt.dtype); return [float(AP(g['yt'][g['dt']==v],s[g['dt']==v])) for v in g['donors']]
def score(W,b,tests,act=same,out=relu): return {n:[v.tolist() for v in count(g['test'][n][0],W,b,g['m'],g['U'],g['test'][n][1],act,out)] for n in tests}
def classify(W,b,out): h5=g['X5']@W.T; hT=g['XT']@W.T.astype(np.float32); return dict(ap_activations=ap(h5,hT),ap_output=ap(out(h5@W+b),out(hT@W.astype(np.float32)+b.astype(np.float32))))
def sample(s,a): z=np.load(OLD/'samples'/f"f{g['f']}_s{s}.npz"); return z[a],(z['weights'].astype(float) if a=='weighted' else None)
def save(name,W,b): np.savez(OUT/'fits'/f"f{g['f']}_{name}.npz",W=W.astype(np.float32),b=b.astype(np.float32))
def job(a):
    what,*a=a; f=g['f']
    if what=='saved':
        p,ck,model=a; _,s,_,arm,_=p.name.split('_'); z=np.load(p/ck); W,b=z['W'].astype(float),z['b'].astype(float); s=int(s[1:]); r=dict(model=model,checkpoint=ck,fold=f,seed=s,arm=arm,score=score(W,b,['natural','shuffled','shuffled_floored'],relu if model=='hidden' else same))
        if model=='original' and ck=='checkpoint_0100.npz': r.update(classify(W,b,relu))
        return r
    if what=='pca':
        s,arm=a; rows,wt=sample(s,arm); X=g['X'][rows].toarray(); wt=np.ones(len(X)) if wt is None else wt; wt=wt/wt.sum(); mu=wt@X; E=(X-mu)*np.sqrt(wt)[:,None]; P=eigh(E.T@E,subset_by_index=[1992,1999])[1].T; c=mu-(mu@P.T)@P
        return dict(model='pca',fold=f,seed=s,arm=arm,score=score(P,c,['natural','shuffled','shuffled_floored'],same,same),score_floored=score(P,c,['natural','shuffled','shuffled_floored']),**classify(P,c,same))
    if what=='arranged':
        s,name=a; rows,_=sample(s,'high'); X=g['X'][rows].toarray(); Y,_=arrange(X,(X-g['m'])@g['U'],name,s*10+f); W,b=train(Y,s,EPOCHS); save(f's{s}_high_{name}',W,b); P,c=pca(Y); tests=list(dict.fromkeys([name,'shuffled','natural']))
        return dict(model='arranged',trained_on=name,fold=f,seed=s,score=score(W,b,tests),pca=score(P,c,[name],same,same),pca_floored=score(P,c,[name]))
    if what=='linear_output':
        s,arm=a; rows,wt=sample(s,arm); W,b=train(g['X'][rows].toarray(),s,EPOCHS,relu_output=False,wt=wt); save(f's{s}_{arm}_linear_output',W,b); return dict(model='linear_output',fold=f,seed=s,arm=arm,score=score(W,b,['natural','shuffled'],same,same),**classify(W,b,same))
if __name__=='__main__':
    t0=time.time(); obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy(); del obs; (OUT/'fits').mkdir(parents=True,exist_ok=True); out=[]
    for f in ([0] if QUICK else range(3)):
        out.append(setup(f,lab,don)); print('fold',f,'ready',round(time.time()-t0),'s',file=sys.stderr,flush=True)
        jobs=[('linear_output',s,a) for s in SEEDS for a in ARMS]+[('arranged',s,n) for s in SEEDS for n in NAMES]+[('pca',s,a) for s in SEEDS for a in ARMS]
        jobs+=[('saved',p,'selected.npz','original') for p in sorted((OLD/'fits').glob(f'f{f}_s*_d8_*_relu')) if (p/'selected.npz').exists()]+[('saved',OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu','checkpoint_0100.npz','original') for s in SEEDS for a in ARMS]+[('saved',NEW/'fits'/f'f{f}_s{s}_d8_{a}_relu','checkpoint_0100.npz','hidden') for s in SEEDS for a in ARMS]
        if QUICK: jobs=jobs[:5]+jobs[12:14]+jobs[15:17]+jobs[-8:]
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(job,jobs,chunksize=1)
        print('fold',f,'done',len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
