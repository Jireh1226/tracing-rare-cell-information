# READ ONLY. Saved networks only; the only thing refitted is the report's logistic regression (500 labels from training donors, C = 1). JSON to stdout.
# The average distinct direction (against monocytes) carried only part of the classification change. Where is the rest?
# Gene space is cut into three orthogonal pieces with training-donor profiles, as between-class and within-class scatter are in discriminant analysis:
#   others  = differences among the other cell types' mean profiles (K-1 dimensions)
#   only    = the one direction of the cDC2 mean profile that no combination of the other types reproduces
#   within  = everything else: how cells differ from their own type's mean
# Patching as in Prakash et al. (ICLR 2024) with a subspace V instead of one direction: W = W_base + (R W_source - W_base) V V', R = orthogonal alignment of the latent axes.
# Also: which cell types outrank cDC2 cells in each condition, and how good the distinct score is on its own without any network.
import sys; sys.path.insert(0,'sharing_mechanism_20261216')
from d_patching import *
def basis(M,tol=1e-8): U,S,_=np.linalg.svd(M,full_matrices=False); return U[:,S>tol*S[0]]
def score(W): return clf(g['X5']@W.T,np.asarray(g['XT']@W.T.astype(np.float32),dtype=float))[2]
def ap(W): return float(np.mean(aps(score(W))['all']))
def mistakes(s):
    above,top,auc={},{},{}
    for v in g['donors']:
        k=g['dt']==v; y,t,x=g['yt'][k],g['tt'][k],s[k]; n=int(y.sum()); half=np.median(x[y]); first=t[np.argsort(-x,kind='stable')[:n]]; o=np.sort(x[y])
        for c in np.unique(t): m=t==c; above.setdefault(c,[]).append(float((x[m]>half).sum()/n)); top.setdefault(c,[]).append(float((first==c).mean())); auc.setdefault(c,[]).append(float(1-np.searchsorted(o,x[m]).mean()/n))
    return dict(above_median={c:float(np.sum(v)/len(g['donors'])) for c,v in above.items()},top_n={c:float(np.sum(v)/len(g['donors'])) for c,v in top.items()},auc={c:float(np.mean(v)) for c,v in auc.items()})
def which_job(a):
    kind,s=a; Ws={x:weights(kind,s,x) for x in ARMS}; V=g['V']; r=dict(cohort=g['cohort'],model=kind,fold=g['f'],seed=s,ap={},mistakes={},patched={})
    for x,W in Ws.items(): z=score(W); r['ap'][x]=float(np.mean(aps(z)['all'])); r['mistakes'][x]=mistakes(z)
    for base,src in [('low','high'),('high','low')]:
        B=Ws[base]; S=orthogonal_procrustes(Ws[src].T,B.T)[0].T@Ws[src]; D=S-B; e={}
        for n,v in V.items(): part=(D@v)@v.T; e[n]=ap(B+part); e['all_but_'+n]=ap(S-part)
        r['patched'][f'{base}<-{src}']=e
    r['change']={n:{x:float(np.square(Ws[x]@v).sum()) for x in ARMS} for n,v in V.items()}; return r
def prepare(X,rows,lab):
    P=g['P']['train']; d=P['cDC2']; T=[t for t in g['nearest'] if t!='cDC2']; T=sorted(T,key=lambda t:np.linalg.norm(d-P[t])); C=np.stack([P[t] for t in T]); O=basis((C[1:]-C[0]).T); u=d-C[0]; u=u-O@(O.T@u); share=float(u@u/((d-C[0])@(d-C[0]))); u=unit(u)[:,None]; B=np.c_[O,u]
    E=X[rows[lab[rows]=='cDC2']].toarray(); E=E-E.mean(0); E=E-(E@B)@B.T; within=np.linalg.svd(E,full_matrices=False)[2][:8].T
    V=dict(others=O,only=u,between=B,cdc2_within8=within,between_and_within8=np.c_[B,within]); near=T[:5]
    for k in [1,2,4,8]: V[f'nearest{k}']=basis(np.stack([d-P[t] for t in T[:k]]).T)
    k=min(8,len(T)-1); far=T[-k-1:]; V['control8']=basis(np.stack([P[far[0]]-P[t] for t in far[1:]]).T); g['V']=V
    q=d-(d@P[g['mono']])/(P[g['mono']]@P[g['mono']])*P[g['mono']]; raw=lambda v:float(np.mean(aps(np.asarray(g['XT']@unit(v).astype(np.float32),dtype=float))['all'])); z5,zt=g['X5'],g['XT']
    return dict(cohort=g['cohort'],model='setup',fold=g['f'],order=T,dims={n:v.shape[1] for n,v in V.items()},only_share=share,raw_ap=dict(distinct=raw(q),shared=raw(P[g['mono']]),whole=raw(d),only=raw(u[:,0])),counts={t:int((g['tt']==t).sum()) for t in np.unique(g['tt'])},donors=[str(v) for v in g['donors']])
if __name__=='__main__':
    t0=time.time(); out=[]; obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy().astype(str),obs.donor_id.to_numpy().astype(str); del obs; seeds=range(10000,10002 if QUICK else 10040)
    for f in ([0] if QUICK else range(3)):
        d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); parts=np.load(d/'partitions.npz')
        def sample(s,a,f=f): z=np.load(OLD/'samples'/f'f{f}_s{s}.npz'); return z[a],(z['weights'].astype(float) if a=='weighted' else None)
        def path(k,s,a,f=f): return {'study':OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'selected.npz','relu100':OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz','linear100':SUP/f'f{f}_s{s}_{a}_linear_output.npz'}[k]
        context('HCA',f,X,parts['test'],parts['train'],parts['probe'],lab,don,[str(v) for v in man['test_donors']],'CD14 Mono',['CD14 Mono'],man['panel_local']['cDC2'],np.eye(2000)[:,:2],sample,path); out.append(prepare(X,parts['train'],lab))
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(which_job,[('study',s) for s in seeds]+[(k,s) for k in ['linear100','pca'] for s in seeds[:5]],chunksize=1)
        print('HCA fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    from study_core import paired_draws, restored_weights, stratified_draw
    from prepare_data import dispersion_scores
    meta=np.load('framework_groundtruth_2026-12-04/stage3/prepared/metadata.npz'); lin=sparse.load_npz('framework_groundtruth_2026-12-04/stage3/prepared/log_cpm.npz').tocsr().astype(np.float64); np.expm1(lin.data,out=lin.data); lin.data/=100; log=lin.copy(); np.log1p(log.data,out=log.data); don=np.array([int(v[5:]) for v in meta['donor']]); lab=meta['cell_type'].astype(str); ids=pd.Index(meta['gene_id']); TEST=[(2,3),(4,5),(6,7),(8,9)]
    for f in ([0] if QUICK else range(4)):
        te,va=TEST[f],TEST[(f+1)%4]; tr=np.flatnonzero(~np.isin(don,te+va)); y=lab[tr]=='cDC2'; probe=np.concatenate([stratified_draw(tr[y],don,lab,100,46100+f),stratified_draw(tr[~y],don,lab,400,46200+f)]); rows=np.setdiff1d(tr,probe); y=lab[rows]=='cDC2'; gap=np.asarray(log[rows[y]].mean(0)).ravel()-np.asarray(log[rows[~y]].mean(0)).ravel(); tp=np.argsort(-gap,kind='stable')[:20]
        sc,ms,_=dispersion_scores(lin[rows]); G=np.sort(list(dict.fromkeys(list(map(int,tp))+[int(j) for j in sorted(np.flatnonzero(np.isfinite(sc)&(ms>0)),key=lambda j:(-sc[j],ids[j]))]))[:2000]); X=log[:,G].astype(np.float64).tocsr(); ea=np.flatnonzero(np.isin(don,te)); mono=[v for v in np.unique(lab) if v.startswith('CD14')][0]
        def sample(s,a,rows=rows,f=f): dr=paired_draws(rows,don,lab,10000,s+1000*f); r=dr['high' if a=='high' else 'low']; return r,(restored_weights(lab[r]=='cDC2') if a=='weighted' else None)
        def path(k,s,a,f=f): return COH/(f'f{f}_s{s}_{a}.npz' if k=='study' else f'f{f}_s{s}_{a}_linear_output.npz')
        context('GSE194122',f,X,ea,rows,probe,lab,don,te,mono,[mono],np.searchsorted(G,np.sort(tp)),np.eye(2000)[:,:2],sample,path); out.append(prepare(X,rows,lab)); sd=range(30000,30002 if QUICK else 30020)
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(which_job,[('study',s) for s in sd]+[('pca',s) for s in sd[:5]],chunksize=1)
        print('GSE194122 fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
