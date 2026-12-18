# Added after ADDENDUM.md (exploratory). Check C again, on real cells: how many programs does a flexible regressor get from the network's
# eight activations, and how many from eight PCA scores? Reading fixed before running, as in check C: a gain of at least
# 0.5 in every fold means the network's eight numbers hold programs that PCA's do not. Otherwise they hold nothing extra. Reuses 4_sensitivity.py as it ran. Writes nothing on the server.
import importlib.util, sys
spec=importlib.util.spec_from_file_location('sens','superposition_test_20261215/4_sensitivity.py'); N=importlib.util.module_from_spec(spec); sys.modules['sens']=N; spec.loader.exec_module(N)
M,np,pd,g,os,json,time,mp=N.M,N.np,N.pd,N.g,N.os,N.json,N.time,N.mp
def job(a):
    s,arm,kind=a; f=g['f']; rows,_=M.sample(s,arm); W=np.load(M.OLD/'fits'/f'f{f}_s{s}_d8_{arm}_relu'/'selected.npz')['W'].astype(float) if kind=='network' else M.pca(g['X'][rows].toarray())[0]
    return dict(check='D',fold=f,seed=s,arm=arm,kind=kind,score=N.flexible(W,s))
if __name__=='__main__':
    t0=time.time(); obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy(); del obs; out=[]
    for f in range(3):
        M.setup(f,lab,don); T=g['X'][np.sort(np.random.default_rng(50+f).permutation(g['tr'])[:20000])].toarray(); g['train_shuffled']=(T,(T-g['m'])@g['U']); g['test']['shuffled']=g['test']['natural']
        with mp.get_context('fork').Pool(int(os.environ.get('N','20'))) as pool: out+=pool.map(job,[(s,'high',k) for s in N.SEEDS for k in ['network','pca']],chunksize=1)
        print('fold',f,'done',round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
