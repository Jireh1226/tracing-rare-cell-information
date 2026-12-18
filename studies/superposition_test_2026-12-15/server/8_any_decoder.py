# The check in ADDENDUM_PUBLISHED.md. The same flexible decoder for the marrow network, the linear-output network and PCA. Reuses 6_published_definitions.py.
import importlib.util, sys
spec=importlib.util.spec_from_file_location('published','superposition_test_20261215/6_published_definitions.py'); P=importlib.util.module_from_spec(spec); sys.modules['published']=P; spec.loader.exec_module(P)
from sklearn.neural_network import MLPRegressor
M,np,pd,g,os,json,time,mp=P.M,P.np,P.pd,P.g,P.os,P.json,P.time,P.mp; QUICK=P.QUICK; CUT=P.CUT
def probe(H,Y,HE,seed): a,b=H.mean(0),H.std(0); return MLPRegressor((128,128),batch_size=256,learning_rate_init=.001,max_iter=2 if QUICK else 60,early_stopping=True,n_iter_no_change=8,random_state=seed).fit((H-a)/b,Y).predict((HE-a)/b)
def job(a):
    kind,s,arm=a; f=g['f']; rows,wt=M.sample(s,arm); X=g['X'][rows].toarray()
    if kind=='study': z=np.load(M.OLD/'fits'/f'f{f}_s{s}_d8_{arm}_relu'/'selected.npz'); W,b,out=z['W'].astype(float),z['b'].astype(float),M.relu
    elif kind=='linear_output': z=np.load(M.OUT/'fits'/f'f{f}_s{s}_{arm}_linear_output.npz'); W,b,out=z['W'].astype(float),z['b'].astype(float),M.same
    else: w=np.ones(len(X)) if wt is None else wt; w=w/w.sum(); mu=w@X; E=(X-mu)*np.sqrt(w)[:,None]; W=P.eigh(E.T@E,subset_by_index=[1992,1999])[1].T; b,out=mu-(mu@W.T)@W,M.same
    r,v=P.measure(W,b,rows,out); own,linear,best=v[:3]; E=g['test_all']; H,HE=X@W.T,E@W.T; tot=np.square(E-E.mean(0)).sum(0); ok=tot>1e-9; flex=np.where(ok,1-np.square(E-probe(H,X,HE,s)).sum(0)/np.where(ok,tot,1),np.nan)
    F,FE=(X-g['m'])@g['U'],(E-g['m'])@g['U']; c,d=F.mean(0),F.std(0); fp=1-np.square(FE-(probe(H,(F-c)/d,HE,s)*d+c)).sum(0)/np.square(FE-FE.mean(0)).sum(0); po,pl,pb=[np.array(r[k]) for k in ('programs_own','programs_linear','programs_linear_best')]
    def count(o,l,bb,x): some=(o>=CUT)|(l>=CUT)|(x>=CUT); return int(some.sum()),int((some&(l<CUT)&(bb<CUT)).sum())
    G,Q=count(own,linear,best,flex),count(po,pl,pb,fp); return dict(model=kind,fold=f,seed=s,arm=arm,genes_any=G[0],genes_nonlinear_any=G[1],genes_flexible=int((flex>=CUT).sum()),genes_own=r['genes_own'],genes_nonlinear_own=r['genes_nonlinear'],genes_linear=r['genes_linear'],programs_any=Q[0],programs_nonlinear_any=Q[1],programs_flexible=fp.round(4).tolist(),flexible=np.round(flex,3).tolist())
if __name__=='__main__':
    t0=time.time(); obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy(); del obs; genes=pd.read_csv('data/raw/gene_metadata.csv.gz',index_col=0).gene_symbols.fillna('').astype(str); out=[]
    for f in ([0] if QUICK else range(3)):
        M.setup(f,lab,don); te=np.load(f'data/processed/fold_{f}/partitions.npz')['test']; g['test_all']=g['X'][np.sort(np.random.default_rng(5+f).permutation(te)[:6000])].toarray(); g['on_value']=np.ones(2000)
        jobs=[(k,s,a) for s in range(10000,10001 if QUICK else 10005) for a in P.ARMS for k in ['study','linear_output','pca']]
        with mp.get_context('fork').Pool(int(os.environ.get('N','14'))) as pool: out+=pool.map(job,jobs,chunksize=1)
        out.append(dict(model='genes',fold=f,genes=genes.reindex(json.loads(P.Path(f'data/processed/fold_{f}/manifest.json').read_text())['gene_ids']).fillna('').tolist())); print('fold',f,'done',round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
