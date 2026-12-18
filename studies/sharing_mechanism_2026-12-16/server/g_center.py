# READ ONLY. Saved networks only, nothing is fitted. JSON to stdout.
# A direction needs a starting point. Does "distinct part falls, shared part flat" depend on which average cell the profiles are measured from?
#   test  = all test cells (used so far)   train = all training-donor cells   types = every cell type counts equally   others = test cells that are not cDC2
#   own   = the training sample of that condition, which contains 5% or 0.5% cDC2 cells, so this starting point itself moves with the condition
import sys; sys.path.insert(0,'sharing_mechanism_20261216')
from d_patching import *
def center_job(a):
    kind,s=a; r=dict(cohort=g['cohort'],model=kind,fold=g['f'],seed=s,v={}); T=np.unique(g['tt']); M=g['means']
    for x in ARMS:
        if kind=='hidden':
            W=weights(kind,s,x); H=relu(np.asarray(g['XT']@W.T.astype(np.float32),dtype=float)); m={t:H[g['tt']==t].mean(0) for t in T}; rows,w=g['sample'](s,x); w=np.ones(len(rows)) if w is None else w
            C=dict(test=H.mean(0),types=np.mean([m[t] for t in T],0),others=H[~g['yt']].mean(0),own=relu(g['X'][rows]@W.T).mean(0)); L=lambda v:v
        else:
            W=weights(kind,s,x); m=M; rows,w=g['sample'](s,x); C=dict(g['centers'],own=np.asarray(g['X'][rows].mean(0)).ravel().astype(float)); L=lambda v:W@v
        e={}
        for n,c0 in C.items():
            for t in g['compare']:
                d,c=m['cDC2']-c0,m[t]-c0; Ld,Lc=L(d),L(c); u=unit(Lc)
                if kind=='hidden': e[f'{n}|{t}']=dict(parallel=float(Ld@u),distinct=float(np.linalg.norm(Ld-(Ld@u)*u)),cosine=float(unit(Ld)@u))
                else: al=(d@c)/(c@c); Lq=L(d-al*c); e[f'{n}|{t}']=dict(shared=float(al*np.linalg.norm(Lc)),leak=float(Lq@u),parallel=float(Ld@u),distinct=float(np.linalg.norm(Lq-(Lq@u)*u)),cosine=float(unit(Ld)@u))
        for t in g['compare']: e[f'gap|{t}']=float(np.linalg.norm(L(m['cDC2'])-L(m[t])))
        r['v'][x]=e
    return r
def ready():
    T=np.unique(g['tt']); mean=lambda k:np.asarray(g['XT'][k].mean(0)).ravel().astype(float); g['means']={t:mean(g['tt']==t) for t in T}; g['centers']=dict(test=mean(np.ones(len(g['tt']),bool)),types=np.mean([g['means'][t] for t in T],0),others=mean(~g['yt']))
if __name__=='__main__':
    t0=time.time(); out=[]; obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy().astype(str),obs.donor_id.to_numpy().astype(str); del obs; seeds=range(10000,10002 if QUICK else 10040)
    for f in range(3):
        d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); parts=np.load(d/'partitions.npz')
        def sample(s,a,f=f): z=np.load(OLD/'samples'/f'f{f}_s{s}.npz'); return z[a],(z['weights'].astype(float) if a=='weighted' else None)
        def path(k,s,a,f=f): return OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'selected.npz'
        context('HCA',f,X,parts['test'],parts['train'],parts['probe'],lab,don,[str(v) for v in man['test_donors']],'CD14 Mono',['CD14 Mono','Pre-cDC'],man['panel_local']['cDC2'],np.eye(2000)[:,:2],sample,path); ready(); g['centers']['train']=np.asarray(X[parts['train']].mean(0)).ravel().astype(float)
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(center_job,[('study',s) for s in seeds]+[('hidden',s) for s in seeds[:5]],chunksize=1)
        print('HCA fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    from study_core import paired_draws, restored_weights, stratified_draw
    from prepare_data import dispersion_scores
    meta=np.load('framework_groundtruth_2026-12-04/stage3/prepared/metadata.npz'); lin=sparse.load_npz('framework_groundtruth_2026-12-04/stage3/prepared/log_cpm.npz').tocsr().astype(np.float64); np.expm1(lin.data,out=lin.data); lin.data/=100; log=lin.copy(); np.log1p(log.data,out=log.data); don=np.array([int(v[5:]) for v in meta['donor']]); lab=meta['cell_type'].astype(str); ids=pd.Index(meta['gene_id']); TEST=[(2,3),(4,5),(6,7),(8,9)]
    for f in range(4):
        te,va=TEST[f],TEST[(f+1)%4]; tr=np.flatnonzero(~np.isin(don,te+va)); y=lab[tr]=='cDC2'; probe=np.concatenate([stratified_draw(tr[y],don,lab,100,46100+f),stratified_draw(tr[~y],don,lab,400,46200+f)]); rows=np.setdiff1d(tr,probe); y=lab[rows]=='cDC2'; gap=np.asarray(log[rows[y]].mean(0)).ravel()-np.asarray(log[rows[~y]].mean(0)).ravel(); tp=np.argsort(-gap,kind='stable')[:20]
        sc,ms,_=dispersion_scores(lin[rows]); G=np.sort(list(dict.fromkeys(list(map(int,tp))+[int(j) for j in sorted(np.flatnonzero(np.isfinite(sc)&(ms>0)),key=lambda j:(-sc[j],ids[j]))]))[:2000]); X=log[:,G].astype(np.float64).tocsr(); ea=np.flatnonzero(np.isin(don,te)); mono=[v for v in np.unique(lab) if v.startswith('CD14')][0]
        def sample(s,a,rows=rows,f=f): dr=paired_draws(rows,don,lab,10000,s+1000*f); r=dr['high' if a=='high' else 'low']; return r,(restored_weights(lab[r]=='cDC2') if a=='weighted' else None)
        def path(k,s,a,f=f): return COH/f'f{f}_s{s}_{a}.npz'
        context('GSE194122',f,X,ea,rows,probe,lab,don,te,mono,[mono],np.searchsorted(G,np.sort(tp)),np.eye(2000)[:,:2],sample,path); ready(); g['centers']['train']=np.asarray(X[rows].mean(0)).ravel().astype(float)
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(center_job,[('study',s) for s in range(30000,30002 if QUICK else 30020)],chunksize=1)
        print('GSE194122 fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
