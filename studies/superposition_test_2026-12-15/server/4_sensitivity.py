# The checks in ADDENDUM.md. Reuses 3_marrow.py as it ran. Writes nothing on the server; results go to standard output.
import importlib.util, sys
spec=importlib.util.spec_from_file_location('marrow','superposition_test_20261215/3_marrow.py'); M=importlib.util.module_from_spec(spec); sys.modules['marrow']=M; spec.loader.exec_module(M)
from sklearn.neural_network import MLPRegressor
np,pd,g,os,json,time,mp,Path=M.np,M.pd,M.g,M.os,M.json,M.time,M.mp,M.Path
QUICK=os.environ.get('QUICK')=='1'; SEEDS=[10000] if QUICK else range(10000,10005); EPOCHS=1 if QUICK else 100
def exclusive(X,S,seed):
    "At most one program on (above two standard deviations) per cell. On and off values are drawn from each program's own real values."
    r=np.random.default_rng(seed); n,k=S.shape; p=(S>2).mean(0); p=p/max(1,p.sum()); new=np.stack([r.choice(S[S[:,j]<=2,j],n) for j in range(k)],1); pick=r.choice(k+1,n,p=np.r_[p,1-p.sum()])
    for j in range(k): ix=np.flatnonzero(pick==j); new[ix,j]=r.choice(S[S[:,j]>2,j],len(ix))
    return X+(new-S)@g['A'].T,new
def within(X,S,types,seed):
    "Each program's scores shuffled separately among cells of the same annotated type."
    r=np.random.default_rng(seed); new=S.copy()
    for t in np.unique(types):
        ix=np.flatnonzero(types==t)
        for j in range(S.shape[1]): new[ix,j]=S[r.permutation(ix),j]
    return X+(new-S)@g['A'].T,new
def flexible(W,s):
    Y,new=g['train_shuffled']; F,G=M.white(new); mu=new.mean(0); H=Y@W.T; a,b=H.mean(0),H.std(0); net=MLPRegressor((128,128),batch_size=256,learning_rate_init=.001,max_iter=2 if QUICK else 60,early_stopping=True,n_iter_no_change=8,random_state=s).fit((H-a)/b,F)
    YE,nE=g['test']['shuffled']; FE,GE=M.white(nE); return M.corr2((net.predict((YE@W.T-a)/b))@np.linalg.inv(G)@GE,FE).tolist()
def job(a):
    what,*a=a; f=g['f']
    if what=='exclusive':
        s,=a; rows,_=M.sample(s,'high'); X=g['X'][rows].toarray(); Y,_=exclusive(X,(X-g['m'])@g['U'],s*10+f); W,b=M.train(Y,s,EPOCHS); P,c=M.pca(Y); return dict(check='A',fold=f,seed=s,score=M.score(W,b,['exclusive','shuffled']),pca_floored=M.score(P,c,['exclusive','shuffled']))
    if what=='saved':
        p,=a; _,s,_,arm,_=p.name.split('_'); z=np.load(p/'selected.npz'); return dict(check='B',fold=f,seed=int(s[1:]),arm=arm,score=M.score(z['W'].astype(float),z['b'].astype(float),['natural','within','shuffled']))
    s,kind=a; rows,_=M.sample(s,'high')
    W=np.load(M.OLD/'fits'/f'f{f}_s{s}_d8_high_relu'/'selected.npz')['W'].astype(float) if kind=='network' else M.pca(g['X'][rows].toarray())[0]; return dict(check='C',fold=f,seed=s,kind=kind,score=flexible(W,s))
if __name__=='__main__':
    t0=time.time(); obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy(); del obs; out=[]
    for f in ([0] if QUICK else range(3)):
        M.setup(f,lab,don); te=np.load(f'data/processed/fold_{f}/partitions.npz')['test']; sub=np.sort(np.random.default_rng(5+f).permutation(te)[:6000]); XA=g['X'][sub].toarray(); SE=(XA-g['m'])@g['U']
        g['test']['exclusive']=exclusive(XA,SE,2000+f); g['test']['within']=within(XA,SE,lab[sub],3000+f)
        T=g['X'][np.sort(np.random.default_rng(50+f).permutation(g['tr'])[:20000])].toarray(); ST=(T-g['m'])@g['U']; n=M.shuffle(ST,np.random.default_rng(4000+f)); g['train_shuffled']=(T+(n-ST)@g['A'].T,n); del T
        F,_=M.white(SE); types=lab[sub]; known=np.stack([pd.Series(F[:,k]).groupby(types).transform('mean').to_numpy() for k in range(20)],1); out.append(dict(check='type',fold=f,score=M.corr2(known,F).tolist(),types=len(set(types)),on_per_cell=np.bincount((SE>2).sum(1),minlength=8).tolist(),on_per_cell_shuffled=np.bincount((g['test']['shuffled'][1]>2).sum(1),minlength=8).tolist()))
        jobs=[('exclusive',s) for s in SEEDS]+[('flexible',s,k) for s in SEEDS for k in ['network','pca']]+[('saved',p) for p in sorted((M.OLD/'fits').glob(f'f{f}_s*_d8_*_relu')) if (p/'selected.npz').exists()][:4 if QUICK else None]
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(job,jobs,chunksize=1)
        print('fold',f,'done',len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
