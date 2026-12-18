# READ ONLY. Saved linear-encoder networks: the study's 360, the 45 ReLU / 45 linear-output pairs at 100 epochs, the second cohort's 300, and PCA on the same samples. Trains no autoencoder; writes JSON to stdout.
# Question: when cDC2 cells become rarer, does the latent space lose the part of their profile that other cells lack (distinct), or gain in the part they have in common with CD14 monocytes (shared)?
# The gene-space profiles d (cDC2) and c (comparison population) are fixed. d = a c + q with q orthogonal to c, so W d = a W c + W q exactly (Bolukbasi et al. 2016 split a vector the same way):
#   shared    = a |W c|                      changes only if the comparison population itself is drawn longer or shorter
#   leak      = part of W q along W c        distinct expression that compression puts on the comparison direction (a true change of angle)
#   distinct  = part of W q orthogonal to W c
# Explanation 1 predicts: distinct falls, shared flat. Explanation 2: shared or leak rises, distinct flat. Explanation 3: both. Explanation 4 (scale): all lengths, including other cell types', move together.
# Lengths depend on scale, so the same is measured with the share of d, c and q inside the row space of W, which no invertible change of the latent axes can alter.
# Identification: the report's logistic regression (500 labels from training donors, C = 1) on z, on z without the shared or the distinct direction, and on [z; one extra score] against [z; 0] (conditional probing, Hewitt et al. 2021).
# Profiles used by any classifier come from training donors only. Scores are on test donors.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import importlib.util, json, time, multiprocessing as mp, numpy as np, pandas as pd
from pathlib import Path
from scipy import sparse
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP
sys.path[:0]=[str(Path('scripts').resolve()),str(Path('open_questions_20261215').resolve())]
spec=importlib.util.spec_from_file_location('marrow','superposition_test_20261215/3_marrow.py'); M=importlib.util.module_from_spec(spec); sys.modules['marrow']=M; spec.loader.exec_module(M)
QUICK=os.environ.get('QUICK')=='1'; OLD,SUP,COH=Path('primary_resolution_2026-11-15'),Path('superposition_test_20261215/fits'),Path('open_questions_20261215/cohort_fits'); ARMS=['high','low','weighted']; relu=M.relu; same=M.same; g={}
def unit(v): return v/np.linalg.norm(v)
def split(W,Q,d,c):
    a=(d@c)/(c@c); q=d-a*c; Lc=W@c; u=unit(Lc); Lq=W@q; leak=Lq@u; inside=lambda v:float(np.square(Q.T@v).sum()/(v@v))
    return dict(shared=float(a*np.linalg.norm(Lc)),leak=float(leak),distinct=float(np.linalg.norm(Lq-leak*u)),length=float(np.linalg.norm(W@d)),comparison=float(np.linalg.norm(Lc)),cosine=float(unit(W@d)@u),kept=inside(d),kept_shared=inside(c),kept_distinct=inside(q))
def clf(z5,zt,zv=None):
    mu,sd=z5.mean(0),z5.std(0); sd=np.where(sd>1e-9,sd,np.inf); c=LogisticRegression(C=1.,max_iter=4000,tol=1e-6).fit((z5-mu)/sd,g['y5']); w=c.coef_[0]/sd; return w,float(c.intercept_[0]-w@mu),zt@w
def aps(s):
    y,t,d=g['yt'],g['tt'],g['dt']; out=dict(all=[],mono=[],rest=[])
    for v in g['donors']:
        k=d==v; m=t==g['mono']; out['all'].append(float(AP(y[k],s[k]))); a=k&(y|m); out['mono'].append(float(AP(y[a],s[a]))); a=k&(y|~m); out['rest'].append(float(AP(y[a],s[a])))
    return out
def judge(W,b,out):
    Q=np.linalg.qr(W.T)[0]; r=dict(test={},train={},types={}); P=g['P']
    for where in ['test','train']:
        for n in g['compare']: r[where][n]=split(W,Q,P[where]['cDC2'],P[where][n])
    for t,n in g['nearest'].items(): r['types'][t]=dict(split(W,Q,P['test'][t],P['test'][n]),nearest=n)
    L=W@g['A']; r['programs']=(L.T@L).tolist(); w=W[:,g['markers']]; o=np.square(w.T@W).sum(1); r['markers']=dict(length2=float(np.square(w).sum(0).mean()),A=float((np.square(w).sum(0)**2/o).mean()),overlap=float((o/np.square(w).sum(0)).mean())); r['scale']=float(np.square(W).sum())
    z5,zt=g['X5']@W.T,np.asarray(g['XT']@W.T.astype(np.float32),dtype=float); d,c=P['train']['cDC2'],P['train'][g['mono']]; q=d-(d@c)/(c@c)*c
    mean=lambda k:zt[k].mean(0); rec=out(zt@W.astype(np.float32)+b.astype(np.float32)); allm=rec.mean(0); dt,ct=P['test']['cDC2'],P['test'][g['mono']]; qt=dt-(dt@ct)/(ct@ct)*ct; gap=rec[g['yt']].mean(0)-allm; gm=rec[g['tt']==g['mono']].mean(0)-allm
    r['output']=dict(cdc2_distinct=float(gap@qt/(qt@qt)),cdc2_shared=float(gap@ct/(dt@ct)),mono_distinct=float(gm@qt/(qt@qt)),mono_shared=float(gm@ct/(ct@ct))); del rec
    w,b0,s=clf(z5,zt); r['ap']=aps(s); gw=W.T@w; n=~g['yt']; sd=s[n].std(); sm=s[g['tt']==g['mono']]
    r['score']=dict(gap=float((s[g['yt']].mean()-s.mean())/sd),from_shared=float(gw@(dt-qt)/sd),from_distinct=float(gw@qt/sd),mono=float((sm.mean()-s.mean())/sd),spread_cdc2=float(s[g['yt']].std()/sd),spread_mono=float(sm.std()/sd))
    Lc=unit(W@c); Ld=W@q; Ld=unit(Ld-(Ld@Lc)*Lc); out_of=lambda z,u:z-np.outer(z@u,u)
    r['ap_without_shared']=aps(clf(out_of(z5,Lc),out_of(zt,Lc))[2]); r['ap_without_distinct']=aps(clf(out_of(z5,Ld),out_of(zt,Ld))[2])
    for n_,v in [('distinct',q),('shared',c)]+[(f'control{i}',v) for i,v in enumerate(g['controls'])]: u=unit(v); r['ap_plus_'+n_]=aps(clf(np.c_[z5,g['X5']@u],np.c_[zt,np.asarray(g['XT']@u.astype(np.float32),dtype=float)])[2])
    # separation of cDC2 cells from monocytes and from all other cells, with donor means removed from the within-type spread (Mahalanobis; unchanged by any invertible change of axes)
    def spread(k): Z=zt[k].copy(); D=g['dt'][k]; [Z.__setitem__(D==v,Z[D==v]-Z[D==v].mean(0)) for v in np.unique(D)]; return Z.T@Z/len(Z)
    m=g['tt']==g['mono']; S=(spread(g['yt'])+spread(m))/2; dl=mean(g['yt'])-mean(m); r['d2_mono']=float(dl@np.linalg.solve(S,dl)); PQ=np.linalg.qr(np.c_[Lc,np.eye(8)])[0][:,1:]; Sp=PQ.T@S@PQ; dp=PQ.T@dl; r['d2_mono_without_shared']=float(dp@np.linalg.solve(Sp,dp))
    u=unit(W@qt-(W@qt@unit(W@ct))*unit(W@ct)); r['axis']=dict(signal=float(dl@u),sd_cdc2=float(np.sqrt(u@spread(g['yt'])@u)),sd_mono=float(np.sqrt(u@spread(m)@u)))
    return r
def pca(rows,wt):
    X=g['X'][rows].toarray().astype(float); w=np.ones(len(X)) if wt is None else wt; w=w/w.sum(); mu=w@X; E=(X-mu)*np.sqrt(w)[:,None]; P=eigh(E.T@E,subset_by_index=[1992,1999])[1].T; return P,mu-(mu@P.T)@P
def job(a):
    kind,s,arm=a; f=g['f']
    if kind=='pca': W,b=pca(*g['sample'](s,arm)); out=same
    else: z=np.load(g['path'](kind,s,arm)); W,b=z['W'].astype(float),z['b'].astype(float); out=same if 'linear' in kind else relu
    return dict(cohort=g['cohort'],model=kind,fold=f,seed=s,arm=arm,**judge(W,b,out))
def context(cohort,f,X,te,tr,probe,lab,don,donors,mono,compare,markers,A,sample,path):
    n=pd.Series(lab[te]).value_counts(); types=[t for t in n.index if n[t]>=100 and (lab[tr]==t).sum()>=20]; mean=lambda r:np.asarray(X[r].mean(0)).ravel().astype(float); P={}
    for where,r in [('test',te),('train',tr)]: m=mean(r); P[where]={t:mean(r[lab[r]==t])-m for t in dict.fromkeys(types+compare+['cDC2'])}
    U=np.stack([unit(P['test'][t]) for t in types]); C=U@U.T; np.fill_diagonal(C,-9); nearest={t:types[int(C[i].argmax())] for i,t in enumerate(types)}
    rng=np.random.default_rng(900+f); others=[t for t in types if t not in ('cDC2',mono)]; controls=[P['train'][t] for t in rng.permutation(others)[:3]]
    g.clear(); g.update(cohort=cohort,f=f,X=X,P=P,nearest=nearest,compare=compare,mono=mono,markers=np.array(markers),A=A,X5=X[probe].toarray().astype(float),y5=lab[probe]=='cDC2',XT=X[te].toarray().astype(np.float32),yt=lab[te]=='cDC2',tt=lab[te],dt=don[te],donors=list(donors),controls=controls,sample=sample,path=path)
    cos=lambda a,b:float(unit(a)@unit(b)); return dict(cohort=cohort,model='setup',fold=f,types={t:int(n[t]) for t in types},nearest=nearest,controls=[str(t) for t in rng.permutation(others)[:0]],donors=[str(v) for v in donors],gene_gram=(A.T@A).tolist(),gene={w:{n_:dict(cosine=cos(P[w]['cDC2'],P[w][n_]),length=float(np.linalg.norm(P[w]['cDC2'])),a=float(P[w]['cDC2']@P[w][n_]/(P[w][n_]@P[w][n_])),comparison=float(np.linalg.norm(P[w][n_]))) for n_ in compare} for w in P},cdc2_test=int((lab[te]=='cDC2').sum()))
if __name__=='__main__':
    t0=time.time(); out=[]; seeds=range(10000,10001 if QUICK else 10040)
    obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); lab,don=obs.AuthorCellType.to_numpy().astype(str),obs.donor_id.to_numpy().astype(str); del obs
    def top(A,U,m,T,l): S=(T-m)@U; return int(S[l=='cDC2'].mean(0).argmax())
    for f in ([0] if QUICK else range(3)):
        d=Path(f'data/processed/fold_{f}'); man=json.loads((d/'manifest.json').read_text()); X=sparse.load_npz(d/'expression_log1p.npz').tocsr().astype(np.float64); parts=np.load(d/'partitions.npz'); te,tr,pr=parts['test'],parts['train'],parts['probe']; t=np.sort(np.random.default_rng(50+f).permutation(tr)[:20000]); T=X[t].toarray(); m,U,A=M.programs(T)
        def sample(s,a,f=f): z=np.load(OLD/'samples'/f'f{f}_s{s}.npz'); return z[a],(z['weights'].astype(float) if a=='weighted' else None)
        def path(k,s,a,f=f): return {'study':OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'selected.npz','relu100':OLD/'fits'/f'f{f}_s{s}_d8_{a}_relu'/'checkpoint_0100.npz','linear100':SUP/f'f{f}_s{s}_{a}_linear_output.npz'}[k]
        e=context('HCA',f,X,te,tr,pr,lab,don,[str(v) for v in man['test_donors']],'CD14 Mono',['CD14 Mono','Pre-cDC'],man['panel_local']['cDC2'],A,sample,path); e['dendritic']=top(A,U,m,T,lab[t]); out.append(e); del T; print('HCA fold',f,'ready',round(time.time()-t0),'s',file=sys.stderr,flush=True)
        jobs=[('study',s,a) for s in seeds for a in ARMS]+[(k,s,a) for k in ['relu100','linear100','pca'] for s in seeds[:5] for a in ARMS]
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(job,jobs,chunksize=1)
        print('HCA fold',f,'done',len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    from study_core import paired_draws, restored_weights, stratified_draw
    from prepare_data import dispersion_scores
    meta=np.load('framework_groundtruth_2026-12-04/stage3/prepared/metadata.npz'); lin=sparse.load_npz('framework_groundtruth_2026-12-04/stage3/prepared/log_cpm.npz').tocsr().astype(np.float64); np.expm1(lin.data,out=lin.data); lin.data/=100; log=lin.copy(); np.log1p(log.data,out=log.data); don=np.array([int(v[5:]) for v in meta['donor']]); lab=meta['cell_type'].astype(str); ids=pd.Index(meta['gene_id']); TEST=[(2,3),(4,5),(6,7),(8,9)]
    for f in ([0] if QUICK else range(4)):     # genes, markers, programs and classifier cells exactly as in 9b_cohort.py
        te,va=TEST[f],TEST[(f+1)%4]; tr=np.flatnonzero(~np.isin(don,te+va)); y=lab[tr]=='cDC2'; probe=np.concatenate([stratified_draw(tr[y],don,lab,100,46100+f),stratified_draw(tr[~y],don,lab,400,46200+f)]); rows=np.setdiff1d(tr,probe); y=lab[rows]=='cDC2'; gap=np.asarray(log[rows[y]].mean(0)).ravel()-np.asarray(log[rows[~y]].mean(0)).ravel(); tp=np.argsort(-gap,kind='stable')[:20]
        sc,ms,_=dispersion_scores(lin[rows]); G=np.sort(list(dict.fromkeys(list(map(int,tp))+[int(j) for j in sorted(np.flatnonzero(np.isfinite(sc)&(ms>0)),key=lambda j:(-sc[j],ids[j]))]))[:2000]); X=log[:,G].astype(np.float64).tocsr(); t=np.sort(np.random.default_rng(50+f).permutation(rows)[:20000]); T=X[t].toarray().astype(float); m,U,A=M.programs(T); ea=np.flatnonzero(np.isin(don,te))
        def sample(s,a,rows=rows,f=f): dr=paired_draws(rows,don,lab,10000,s+1000*f); r=dr['high' if a=='high' else 'low']; return r,(restored_weights(lab[r]=='cDC2') if a=='weighted' else None)
        def path(k,s,a,f=f): return COH/(f'f{f}_s{s}_{a}.npz' if k=='study' else f'f{f}_s{s}_{a}_linear_output.npz')
        mono=[v for v in np.unique(lab) if v.startswith('CD14')][0]; e=context('GSE194122',f,X,ea,rows,probe,lab,don,te,mono,[mono],np.searchsorted(G,np.sort(tp)),A,sample,path); e['dendritic']=top(A,U,m,T,lab[t]); out.append(e); del T; print('GSE194122 fold',f,'ready',round(time.time()-t0),'s',mono,file=sys.stderr,flush=True)
        sd=range(30000,30001 if QUICK else 30020); lo=sorted({int(p.name.split('_')[1][1:]) for p in COH.glob(f'f{f}_*_linear_output.npz')}); jobs=[('study',s,a) for s in sd for a in ARMS]+[('linear_output',s,a) for s in lo[:1 if QUICK else 99] for a in ARMS]+[('pca',s,a) for s in sd[:5] for a in ARMS]
        with mp.get_context('fork').Pool(24) as pool: out+=pool.map(job,jobs,chunksize=1)
        print('GSE194122 fold',f,'done',len(out),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
