# Question 9d with the published definitions (Prieto et al., ICLR 2026; see superposition_test_2026-12-15/PLAN_PUBLISHED.md, Test 1) in the new cohort.
# Uses the networks saved by 9b_cohort.py (all seeds). The linear-output networks are also scored with 9b's classifier, to repeat question 2 in this cohort. Trains the same network with a linear output and fits PCA on the same samples for the first five seeds.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import importlib.util
def load(name,path): s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); sys.modules[name]=m; s.loader.exec_module(m); return m
B=load('cohort','open_questions_20261215/9b_cohort.py'); P=load('published','superposition_test_20261215/6_published_definitions.py')
np,pd,json,time,mp,sparse,eigh,fast,M,C=B.np,B.pd,B.json,B.time,B.mp,B.sparse,B.eigh,B.fast,P.M,B.C; QUICK=B.QUICK; FIVE=range(30000,30001 if QUICK else 30005); ARMS=B.ARMS
def job(a):
    kind,s,arm=a; d=C['d']; dr=B.paired_draws(d['rows'],C['don'],C['lab'],10000,s+1000*d['f']); rows=dr['high' if arm=='high' else 'low']; y=C['lab'][rows]=='cDC2'; X=d['X'][rows].toarray(); wt=B.restored_weights(y) if arm=='weighted' else None
    if kind=='pca': w=np.ones(len(X)) if wt is None else wt; w=w/w.sum(); X=X.astype(float); mu=w@X; E=(X-mu)*np.sqrt(w)[:,None]; W=eigh(E.T@E,subset_by_index=[1992,1999])[1].T; b,out=mu-(mu@W.T)@W,M.same
    elif kind=='study': q=np.load(B.FITS/f"f{d['f']}_s{s}_{arm}.npz"); W,b,out=q['W'].astype(float),q['b'].astype(float),M.relu
    else:
        B.seed_all(s); m=B.TiedAE(2000,8,True); K=dict(best=np.inf)
        def after(ep,W,b):
            if ep%2 and not QUICK: return
            e=fast.mse(d['V'],W,b,relu_output=False)
            if e<K['best']: K.update(best=e,W=W.copy(),b=b.copy())
        fast.train(X,m.W.detach().numpy(),m.b.detach().numpy(),s,B.EPOCHS,wt=wt,relu_output=False,after=after); W,b,out=K['W'].astype(float),K['b'].astype(float),M.same
    extra={}
    if kind=='linear_output': np.savez(B.FITS/f"f{d['f']}_s{s}_{arm}_linear_output.npz",W=W,b=b); extra=dict(judge=B.judge(W,b,out))
    r,_=P.measure(W,b,rows,out); return dict(model=kind,fold=d['f'],seed=s,arm=arm,**r,**extra)
if __name__=='__main__':
    t0=time.time(); meta=np.load('framework_groundtruth_2026-12-04/stage3/prepared/metadata.npz'); lin=sparse.load_npz('framework_groundtruth_2026-12-04/stage3/prepared/log_cpm.npz').tocsr().astype(np.float64); np.expm1(lin.data,out=lin.data); lin.data/=100; log=lin.copy(); np.log1p(log.data,out=log.data); don=np.array([int(v[5:]) for v in meta['donor']]); lab=meta['cell_type'].astype(str); C.update(don=don,lab=lab); ids=pd.Index(meta['gene_id']); out=[]
    for f in ([0] if QUICK else range(4)):
        te,va=B.TEST[f],B.TEST[(f+1)%4]; tr=np.flatnonzero(~np.isin(don,te+va)); y=lab[tr]=='cDC2'; probe=np.concatenate([B.stratified_draw(tr[y],don,lab,100,46100+f),B.stratified_draw(tr[~y],don,lab,400,46200+f)]); rows=np.setdiff1d(tr,probe); y=lab[rows]=='cDC2'; gap=np.asarray(log[rows[y]].mean(0)).ravel()-np.asarray(log[rows[~y]].mean(0)).ravel(); top=np.argsort(-gap,kind='stable')[:20]
        score,ms,_=B.dispersion_scores(lin[rows]); q=np.sort(list(dict.fromkeys(list(map(int,top))+[int(j) for j in sorted(np.flatnonzero(np.isfinite(score)&(ms>0)),key=lambda j:(-score[j],ids[j]))]))[:2000]); X=log[:,q].astype(np.float32).tocsr(); t=np.sort(np.random.default_rng(50+f).permutation(rows)[:20000]); m,U,A=M.programs(X[t].toarray().astype(float)); e=np.sort(np.random.default_rng(5+f).permutation(np.flatnonzero(np.isin(don,te)))[:6000]); tc=X[rows]
        P.g.update(X=X.astype(np.float64).tocsr(),test_all=X[e].toarray().astype(float),on_value=np.asarray(tc.sum(0)).ravel()/np.maximum(np.diff(tc.tocsc().indptr),1),m=m,U=U); T=X[t].toarray().astype(float); e_all=np.flatnonzero(np.isin(don,te)); E=P.g['test_all']; ST,SE=(T-m)@U,(E-m)@U; n=M.shuffle(SE,np.random.default_rng(1000+f)); v=np.flatnonzero(np.isin(don,va)); k=ST[lab[t]=='cDC2'].mean(0)
        C['d']=dict(f=f,X=X,rows=rows,V=X[v].toarray(),T=T,E=E,ST=ST,SE=SE,m=m,U=U,shuffled=(E+(n-SE)@A.T,n),X5=X[probe],y5=lab[probe]=='cDC2',Xv=X[v],yv=lab[v]=='cDC2',Xt=X[e_all],yt=lab[e_all]=='cDC2',dt=don[e_all],donors=list(te)); out.append(dict(model='setup',fold=f,dendritic=int(np.argmax(k)),test=list(te)))
        jobs=[(k,s,a) for k in ['linear_output','study','pca'] for s in (B.SEEDS if k=='study' else FIVE) for a in ARMS]
        with mp.get_context('fork').Pool(int(os.environ.get('N','30'))) as pool: out+=pool.map(job,jobs,chunksize=1)
        print('fold',f,'done',round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
