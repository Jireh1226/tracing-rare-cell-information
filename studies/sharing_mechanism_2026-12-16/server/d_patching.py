# READ ONLY. Saved networks only; the only thing refitted is the report's logistic regression (500 labels from training donors, C = 1). JSON to stdout.
# Cross-model patching (Prakash et al., ICLR 2024): paired networks share cells, starting weights and batch order. The base network keeps all of its weights except its response to ONE gene-space direction v,
#   W_patched = W_base + (R W_source - W_base) v v'      R = orthogonal alignment of the source's latent axes to the base's (changes nothing about the source network)
# v is the distinct part of the cDC2 profile, the shared part (monocyte profile), or another cell type's profile as a control, all from training donors.
# If losing the distinct part causes the AP loss: patching it into the 0.5% network restores AP, patching the shared part does not, and patching the weaker response into the 5% network lowers AP by the same amount.
# If growth of the shared part causes it, the shared patch does both instead.
import sys; sys.path.insert(0,'sharing_mechanism_20261216')
from c_directions import *
from scipy.linalg import orthogonal_procrustes
def align(src,base,v): k=np.eye(1)[0,0]; a=src-np.outer(src@v,v); b=base-np.outer(base@v,v); R=orthogonal_procrustes(a.T,b.T)[0].T; return R@src
def ap_of(W,act=same): z5,zt=act(g['X5']@W.T),act(np.asarray(g['XT']@W.T.astype(np.float32),dtype=float)); return float(np.mean(aps(clf(z5,zt)[2])['all']))
def weights(kind,s,a):
    if kind=='pca': return pca(*g['sample'](s,a))[0]
    if kind=='hidden': return np.load(Path('neuron_sharing_20261215/fits')/f"f{g['f']}_s{s}_d8_{a}_relu"/'checkpoint_0100.npz')['W'].astype(float)
    return np.load(g['path'](kind,s,a))['W'].astype(float)
def patch_job(a):
    kind,s=a; act=relu if kind=='hidden' else same; Ws={x:weights(kind,s,x) for x in ARMS}; P=g['P']['train']; d,c=P['cDC2'],P[g['mono']]; q=d-(d@c)/(c@c)*c; V=dict(distinct=unit(q),shared=unit(c),**{f'control{i}':unit(v) for i,v in enumerate(g['controls'])})
    r=dict(cohort=g['cohort'],model=kind,fold=g['f'],seed=s,ap={x:ap_of(W,act) for x,W in Ws.items()},patched={})
    for base,src in [('low','high'),('high','low'),('low','weighted'),('weighted','low')]:
        e={}
        for n,v in V.items(): S=align(Ws[src],Ws[base],v) if kind!='hidden' else Ws[src]; e[n]=ap_of(Ws[base]+np.outer((S-Ws[base])@v,v),act)
        v=V['distinct']; S=align(Ws[src],Ws[base],v) if kind!='hidden' else Ws[src]; e['everything_else']=ap_of(S-np.outer((S-Ws[base])@v,v),act); e['distinct_unaligned']=ap_of(Ws[base]+np.outer((Ws[src]-Ws[base])@v,v),act); r['patched'][f'{base}<-{src}']=e
    # other cell types against the same monocyte profile (control for the direction result), and where the 20 markers' output on cDC2 cells comes from (signal and interference as in Prieto et al. 2026, Eq. 4)
    T=g['P']['test']; r['against_mono']={x:{t:split(W,np.linalg.qr(W.T)[0],T[t],T[g['mono']]) for t in g['nearest'] if t!=g['mono']} for x,W in Ws.items()} if kind=='study' else {}
    if kind!='hidden':
        d,c=T['cDC2'],T[g['mono']]; al=(d@c)/(c@c); M=g['markers']; n=d[M]@d[M]; r['marker_output']={}
        for x,W in Ws.items(): w=W[:,M]; o=np.square(w).sum(0); sh=w.T@(W@(al*c)); di=w.T@(W@(d-al*c)); r['marker_output'][x]=dict(own=float(d[M]@(o*d[M])/n),shared=float(d[M]@(sh-o*al*c[M])/n),distinct=float(d[M]@(di-o*(d-al*c)[M])/n))
    else:
        r['hidden']={}
        for x,W in Ws.items():
            b=np.load(Path('neuron_sharing_20261215/fits')/f"f{g['f']}_s{s}_d8_{x}_relu"/'checkpoint_0100.npz')['b'].astype(float); H=relu(np.asarray(g['XT']@W.T.astype(np.float32),dtype=float)); m=H.mean(0); D=H[g['yt']].mean(0)-m; o=relu(H@W+b); om=o.mean(0); e={}
            for n in g['compare']:
                C=H[g['tt']==n].mean(0)-m; u=unit(C); d,c=T['cDC2'],T[n]; qq=d-(d@c)/(c@c)*c; og=o[g['yt']].mean(0)-om; oc=o[g['tt']==n].mean(0)-om; e[n]=dict(parallel=float(D@u),orthogonal=float(np.linalg.norm(D-(D@u)*u)),comparison=float(np.linalg.norm(C)),cosine=float(unit(D)@u),out_distinct=float(og@qq/(qq@qq)),out_shared=float(og@c/(d@c)),comparison_out_distinct=float(oc@qq/(qq@qq)),comparison_out_shared=float(oc@c/(c@c)))
            r['hidden'][x]=e
    return r
if __name__=='__main__':
    t0=time.time(); out=[]; obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy().astype(str),obs.donor_id.to_numpy().astype(str); del obs; seeds=range(10000,10002 if QUICK else 10040)
    for f in ([0] if QUICK else range(3)):
        d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); parts=np.load(d/'partitions.npz')
        def sample(s,a,f=f): z=np.load(OLD/'samples'/f'f{f}_s{s}.npz'); return z[a],(z['weights'].astype(float) if a=='weighted' else None)
        def path(k,s,a,f=f): return {'study':OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'selected.npz','relu100':OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz','linear100':SUP/f'f{f}_s{s}_{a}_linear_output.npz'}[k]
        context('HCA',f,X,parts['test'],parts['train'],parts['probe'],lab,don,[str(v) for v in man['test_donors']],'CD14 Mono',['CD14 Mono','Pre-cDC'],man['panel_local']['cDC2'],np.eye(2000)[:,:2],sample,path)
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(patch_job,[('study',s) for s in seeds]+[(k,s) for k in ['relu100','linear100','hidden','pca'] for s in seeds[:5]],chunksize=1)
        print('HCA fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    from study_core import paired_draws, restored_weights, stratified_draw
    from prepare_data import dispersion_scores
    meta=np.load('framework_groundtruth_2026-12-04/stage3/prepared/metadata.npz'); lin=sparse.load_npz('framework_groundtruth_2026-12-04/stage3/prepared/log_cpm.npz').tocsr().astype(np.float64); np.expm1(lin.data,out=lin.data); lin.data/=100; log=lin.copy(); np.log1p(log.data,out=log.data); don=np.array([int(v[5:]) for v in meta['donor']]); lab=meta['cell_type'].astype(str); ids=pd.Index(meta['gene_id']); TEST=[(2,3),(4,5),(6,7),(8,9)]
    for f in ([0] if QUICK else range(4)):
        te,va=TEST[f],TEST[(f+1)%4]; tr=np.flatnonzero(~np.isin(don,te+va)); y=lab[tr]=='cDC2'; probe=np.concatenate([stratified_draw(tr[y],don,lab,100,46100+f),stratified_draw(tr[~y],don,lab,400,46200+f)]); rows=np.setdiff1d(tr,probe); y=lab[rows]=='cDC2'; gap=np.asarray(log[rows[y]].mean(0)).ravel()-np.asarray(log[rows[~y]].mean(0)).ravel(); tp=np.argsort(-gap,kind='stable')[:20]
        sc,ms,_=dispersion_scores(lin[rows]); G=np.sort(list(dict.fromkeys(list(map(int,tp))+[int(j) for j in sorted(np.flatnonzero(np.isfinite(sc)&(ms>0)),key=lambda j:(-sc[j],ids[j]))]))[:2000]); X=log[:,G].astype(np.float64).tocsr(); ea=np.flatnonzero(np.isin(don,te)); mono=[v for v in np.unique(lab) if v.startswith('CD14')][0]
        def sample(s,a,rows=rows,f=f): dr=paired_draws(rows,don,lab,10000,s+1000*f); r=dr['high' if a=='high' else 'low']; return r,(restored_weights(lab[r]=='cDC2') if a=='weighted' else None)
        def path(k,s,a,f=f): return COH/(f'f{f}_s{s}_{a}.npz' if k=='study' else f'f{f}_s{s}_{a}_linear_output.npz')
        context('GSE194122',f,X,ea,rows,probe,lab,don,te,mono,[mono],np.searchsorted(G,np.sort(tp)),np.eye(2000)[:,:2],sample,path)
        lo=sorted({int(p.name.split('_')[1][1:]) for p in COH.glob(f'f{f}_*_linear_output.npz')}); sd=range(30000,30002 if QUICK else 30020)
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(patch_job,[('study',s) for s in sd]+[('linear_output',s) for s in lo[:1 if QUICK else 99]]+[('pca',s) for s in sd[:5]],chunksize=1)
        print('GSE194122 fold',f,len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
