# Test 1 in PLAN_PUBLISHED.md: the definitions of superposition in Prieto et al. (ICLR 2026, Eq. 1, Definitions 1 to 3, Section 4, Appendix A),
# applied to the saved marrow networks with genes as the known input features, and then to the gene programs. Reuses 3_marrow.py for data and programs.
# R2 is computed as in their finalize_r2 (1 - residual / total sum of squares on held-out samples). Writes nothing on the server.
import importlib.util, sys
spec=importlib.util.spec_from_file_location('marrow','superposition_test_20261215/3_marrow.py'); M=importlib.util.module_from_spec(spec); sys.modules['marrow']=M; spec.loader.exec_module(M)
np,pd,g,os,json,time,mp,Path,eigh=M.np,M.pd,M.g,M.os,M.json,M.time,M.mp,M.Path,M.eigh
QUICK=os.environ.get('QUICK')=='1'; relu=M.relu; CUT=.5; ARMS=['high','low','weighted']
one=lambda h:np.c_[np.ones(len(h)),h]
def r2(sse,y,mean,n): tot=np.square(y).sum(0,dtype=np.float64)-n*mean**2; return np.where(tot>1e-9,1-sse/np.where(tot>1e-9,tot,1),np.nan)
def measure(W,b,rows,out):
    X=g['X'][rows].toarray(); E=g['test_all']; n=len(E); hT,hE=X@W.T,E@W.T; tot=np.square(E).sum(0)-n*E.mean(0)**2; ok=tot>1e-9; R=lambda P:np.where(ok,1-np.square(E-P).sum(0)/np.where(ok,tot,1),np.nan)
    own=R(out(hE@W+b)); B=np.linalg.lstsq(one(hT),X,rcond=None)[0]; linear=R(one(hE)@B); best=R(one(hE)@np.linalg.lstsq(one(hE),E,rcond=None)[0])
    v=g['on_value']; G=W.T@W; P=out(G*v[:,None]+b); T=np.diag(v); single=1-np.square(P-T).sum(0)/np.maximum(np.square(T).sum(0)-len(v)*T.mean(0)**2,1e-12)
    rec=(own>=CUT)|(linear>=CUT); non=(own>=CUT)&(linear<CUT)&(best<CUT); L=np.linalg.norm(W,axis=0); C=np.abs(G/np.maximum(np.outer(L,L),1e-12)); np.fill_diagonal(C,0); i=np.flatnonzero(rec)
    fT,fE=(X-g['m'])@g['U'],(E-g['m'])@g['U']; tp=np.square(fE-fE.mean(0)).sum(0); Q=lambda p:1-np.square(fE-p).sum(0)/tp; dT,dE=(out(hT@W+b)-g['m'])@g['U'],(out(hE@W+b)-g['m'])@g['U']; sl=((dT-dT.mean(0))*(fT-fT.mean(0))).sum(0)/np.maximum(np.square(dT-dT.mean(0)).sum(0),1e-30)
    po=Q(fT.mean(0)+(dE-dT.mean(0))*sl); pl=Q(one(hE)@np.linalg.lstsq(one(hT),fT,rcond=None)[0]); pb=Q(one(hE)@np.linalg.lstsq(one(hE),fE,rcond=None)[0])
    return dict(genes_recovered=int(rec.sum()),genes_own=int((own>=CUT).sum()),genes_linear=int((linear>=CUT).sum()),genes_linear_best=int((best>=CUT).sum()),genes_nonlinear=int(non.sum()),weakest_overlap=float(C[np.ix_(i,i)].max(1).min()) if len(i)>1 else None,single_of_recovered=float(np.nanmean(single[rec])) if rec.any() else None,recovered_alone=int((single[rec]>=CUT).sum()),own_of_recovered=float(own[rec].mean()) if rec.any() else None,
        programs_own=po.tolist(),programs_linear=pl.tolist(),programs_linear_best=pb.tolist()),np.round([own,linear,best,single],4)
def job(a):
    kind,s,arm=a; f=g['f']; rows,wt=M.sample(s,arm)
    if kind=='study': z=np.load(M.OLD/'fits'/f'f{f}_s{s}_d8_{arm}_relu'/'selected.npz'); W,b,out=z['W'].astype(float),z['b'].astype(float),relu
    elif kind=='linear_output': z=np.load(M.OUT/'fits'/f'f{f}_s{s}_{arm}_linear_output.npz'); W,b,out=z['W'].astype(float),z['b'].astype(float),M.same
    else:
        X=g['X'][rows].toarray(); w=np.ones(len(X)) if wt is None else wt; w=w/w.sum(); mu=w@X; E=(X-mu)*np.sqrt(w)[:,None]; W=eigh(E.T@E,subset_by_index=[1992,1999])[1].T; b,out=mu-(mu@W.T)@W,M.same
    r,v=measure(W,b,rows,out); return dict(model=kind,fold=f,seed=s,arm=arm,**r),v
if __name__=='__main__':
    t0=time.time(); obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy(); del obs; genes=pd.read_csv('data/raw/gene_metadata.csv.gz',index_col=0).gene_symbols.fillna('').astype(str); out=[]
    for f in ([0] if QUICK else range(3)):
        M.setup(f,lab,don); te=np.load(f'data/processed/fold_{f}/partitions.npz')['test']; g['test_all']=g['X'][np.sort(np.random.default_rng(5+f).permutation(te)[:6000])].toarray(); tr=g['X'][g['tr']]; g['on_value']=np.asarray(tr.sum(0)).ravel()/np.maximum(np.diff(tr.tocsc().indptr),1); del tr
        seeds=range(10000,10002 if QUICK else 10040); jobs=[('study',s,a) for s in seeds for a in ARMS]+[(k,s,a) for k in ['linear_output','pca'] for s in seeds[:5] for a in ARMS]
        with mp.get_context('fork').Pool(int(os.environ.get('N','24'))) as pool: R=pool.map(job,jobs,chunksize=1)
        out+=[r for r,_ in R]; ids=json.loads(Path(f'data/processed/fold_{f}/manifest.json').read_text())['gene_ids']
        for k in ['study','linear_output','pca']:
            for a in ARMS: V=np.mean([v for r,v in R if r['model']==k and r['arm']==a],0); out.append(dict(model='gene_means',of=k,fold=f,arm=a,genes=genes.reindex(ids).fillna('').tolist(),own=np.round(V[0],3).tolist(),linear=np.round(V[1],3).tolist(),best=np.round(V[2],3).tolist(),single=np.round(V[3],3).tolist()))
        print('fold',f,'done',round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
