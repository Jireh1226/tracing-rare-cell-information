# READ ONLY. Saved networks only, nothing is fitted. JSON to stdout.
# Why does linear separation of cDC2 cells fall? Squared Mahalanobis distance D2 = delta' S^-1 delta, the quantity that decides how well the best linear rule separates two groups with equal spread (Fisher; Mahalanobis).
# delta = latent difference in means = shared part (along the monocyte profile) + distinct part; S = spread of the two groups around their means (donor means removed).
# Three-factor standardization (Das Gupta 1993): swap one factor at a time between paired networks, averaged over the six orders. Latent axes aligned by an orthogonal rotation, which changes neither network.
import sys; sys.path.insert(0,'sharing_mechanism_20261216')
from d_patching import *
from itertools import permutations
def cov(Z,D): Z=Z.copy(); [Z.__setitem__(D==v,Z[D==v]-Z[D==v].mean(0)) for v in np.unique(D)]; return Z.T@Z/len(Z)
def spread_job(a):
    kind,s=a; T=g['P']['test']; d,c=T['cDC2'],T[g['mono']]; al=(d@c)/(c@c); q=d-al*c; y=g['yt']; m=g['tt']==g['mono']; p=y.mean(); r=dict(cohort=g['cohort'],model=kind,fold=g['f'],seed=s,D2={},parts={}); N={}
    ref=weights(kind,s,'low')
    for x in ARMS:
        W=weights(kind,s,x); W=orthogonal_procrustes(W.T,ref.T)[0].T@W; Z=np.asarray(g['XT']@W.T.astype(np.float32),dtype=float); SD=cov(Z[y],g['dt'][y]); N[x]=dict(mono=((al-1)*W@c,W@q,(SD+cov(Z[m],g['dt'][m]))/2),others=(al*W@c/(1-p),W@q/(1-p),(SD+cov(Z[~y],g['dt'][~y]))/2))
    f=lambda sh,di,S:float((sh+di)@np.linalg.solve(S,sh+di))
    for k in ['mono','others']:
        r['D2'][k]={x:f(*N[x][k]) for x in ARMS}
        for A,B in [('high','low'),('low','weighted')]:
            e=np.zeros(3)
            for o in permutations(range(3)):
                now=list(N[A][k])
                for i in o: b=f(*now); now[i]=N[B][k][i]; e[i]+=(f(*now)-b)/6
            r['parts'][f'{k}|{A}->{B}']=dict(shared=e[0],distinct=e[1],spread=e[2])
    return r
if __name__=='__main__':
    t0=time.time(); out=[]; obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy().astype(str),obs.donor_id.to_numpy().astype(str); del obs; seeds=range(10000,10002 if QUICK else 10040)
    for f in range(3):
        d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); parts=np.load(d/'partitions.npz')
        def sample(s,a,f=f): z=np.load(OLD/'samples'/f'f{f}_s{s}.npz'); return z[a],(z['weights'].astype(float) if a=='weighted' else None)
        def path(k,s,a,f=f): return {'study':OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'selected.npz','relu100':OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz','linear100':SUP/f'f{f}_s{s}_{a}_linear_output.npz'}[k]
        context('HCA',f,X,parts['test'],parts['train'],parts['probe'],lab,don,[str(v) for v in man['test_donors']],'CD14 Mono',['CD14 Mono'],man['panel_local']['cDC2'],np.eye(2000)[:,:2],sample,path)
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(spread_job,[('study',s) for s in seeds]+[(k,s) for k in ['relu100','linear100','pca'] for s in seeds[:5]],chunksize=1)
        print('HCA fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    from study_core import paired_draws, restored_weights, stratified_draw
    from prepare_data import dispersion_scores
    meta=np.load('framework_groundtruth_2026-12-04/stage3/prepared/metadata.npz'); lin=sparse.load_npz('framework_groundtruth_2026-12-04/stage3/prepared/log_cpm.npz').tocsr().astype(np.float64); np.expm1(lin.data,out=lin.data); lin.data/=100; log=lin.copy(); np.log1p(log.data,out=log.data); don=np.array([int(v[5:]) for v in meta['donor']]); lab=meta['cell_type'].astype(str); ids=pd.Index(meta['gene_id']); TEST=[(2,3),(4,5),(6,7),(8,9)]
    for f in range(4):
        te,va=TEST[f],TEST[(f+1)%4]; tr=np.flatnonzero(~np.isin(don,te+va)); y=lab[tr]=='cDC2'; probe=np.concatenate([stratified_draw(tr[y],don,lab,100,46100+f),stratified_draw(tr[~y],don,lab,400,46200+f)]); rows=np.setdiff1d(tr,probe); y=lab[rows]=='cDC2'; gap=np.asarray(log[rows[y]].mean(0)).ravel()-np.asarray(log[rows[~y]].mean(0)).ravel(); tp=np.argsort(-gap,kind='stable')[:20]
        sc,ms,_=dispersion_scores(lin[rows]); G=np.sort(list(dict.fromkeys(list(map(int,tp))+[int(j) for j in sorted(np.flatnonzero(np.isfinite(sc)&(ms>0)),key=lambda j:(-sc[j],ids[j]))]))[:2000]); X=log[:,G].astype(np.float64).tocsr(); ea=np.flatnonzero(np.isin(don,te)); mono=[v for v in np.unique(lab) if v.startswith('CD14')][0]
        def sample(s,a,rows=rows,f=f): dr=paired_draws(rows,don,lab,10000,s+1000*f); r=dr['high' if a=='high' else 'low']; return r,(restored_weights(lab[r]=='cDC2') if a=='weighted' else None)
        def path(k,s,a,f=f): return COH/(f'f{f}_s{s}_{a}.npz' if k=='study' else f'f{f}_s{s}_{a}_linear_output.npz')
        context('GSE194122',f,X,ea,rows,probe,lab,don,te,mono,[mono],np.searchsorted(G,np.sort(tp)),np.eye(2000)[:,:2],sample,path); sd=range(30000,30002 if QUICK else 30020)
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(spread_job,[('study',s) for s in sd]+[('pca',s) for s in sd[:5]],chunksize=1)
        print('GSE194122 fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
