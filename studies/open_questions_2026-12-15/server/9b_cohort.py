# Questions 9b, 9c and 9d. Marrow cells from nine other donors (GSE194122). Genes, programs, decorrelation, readouts and classifiers come from training donors.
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
from study_core import TiedAE, seed_all, paired_draws, restored_weights, stratified_draw
from prepare_data import dispersion_scores
import fast
spec=importlib.util.spec_from_file_location('marrow','superposition_test_20261215/3_marrow.py'); M=importlib.util.module_from_spec(spec); sys.modules['marrow']=M; spec.loader.exec_module(M)
QUICK=os.environ.get('QUICK')=='1'; SEEDS=range(30000,30001 if QUICK else 30020); EPOCHS=8 if QUICK else 800; ARMS=['high','low','weighted']; relu=M.relu; C={}; TEST=[(2,3),(4,5),(6,7),(8,9)]; FITS=Path('open_questions_20261215/cohort_fits'+('_quick' if QUICK else '')); FITS.mkdir(exist_ok=True)
def r2(a,b): a,b=a-a.mean(0),b-b.mean(0); return (a*b).sum(0)**2/np.maximum((a*a).sum(0)*(b*b).sum(0),1e-30)
def outside(p,y): return 1-((p-y)**2).sum(0)/((y-y.mean(0))**2).sum(0)
def judge(W,b,out):
    "Everything is fitted on training donors. Scores on test donors only."
    d=C['d']; one=lambda h:np.c_[np.ones(len(h)),h]; hT,hE=d['T']@W.T,d['E']@W.T; B=np.linalg.lstsq(one(hT),d['ST'],rcond=None)[0]; lin=one(hE)@B; read=lambda h:(out(h@W+b)-d['m'])@d['U']; dT,dE=read(hT),read(hE); sl=((dT-dT.mean(0))*(d['ST']-d['ST'].mean(0))).sum(0)/np.maximum(((dT-dT.mean(0))**2).sum(0),1e-30)
    res=dict(linear=r2(lin,d['SE']).tolist(),decoder=r2(dE,d['SE']).tolist(),linear_outside=outside(lin,d['SE']).tolist(),decoder_outside=outside(d['ST'].mean(0)+(dE-dT.mean(0))*sl,d['SE']).tolist(),shuffled=M.count(d['shuffled'][0],W,b,d['m'],d['U'],d['shuffled'][1],M.same,out)[0].tolist(),natural=M.count(d['E'],W,b,d['m'],d['U'],d['SE'],M.same,out)[0].tolist())
    w=W.astype(np.float32).T; z5,zv,zt=[np.asarray(d[k]@w,dtype=float) for k in ('X5','Xv','Xt')]; mu,sd=z5.mean(0),z5.std(0); c=LogisticRegression(C=1.,max_iter=4000,tol=1e-6).fit((z5-mu)/sd,d['y5']); sv,st=[c.decision_function((z-mu)/sd) for z in (zv,zt)]; neg=np.sort(sv[~d['yv']])[::-1]; cut=np.nextafter(neg[len(neg)//100],np.inf); rows=[]
    for v in d['donors']: k=d['dt']==v; y=d['yt'][k]; rows.append(dict(donor=v,cells=int(y.sum()),others=int((~y).sum()),ap=float(AP(y,st[k])),missed=int((st[k][y]<cut).sum()),false_positives=int((st[k][~y]>=cut).sum())))
    return dict(res,donors=rows,validation_false_positives=int((neg>=cut).sum()),validation_others=len(neg))
def job(a):
    what,s,arm=a; d=C['d']; dr=paired_draws(d['rows'],C['don'],C['lab'],10000,s+1000*d['f']); rows=dr['high' if arm=='high' else 'low']; y=C['lab'][rows]=='cDC2'; assert y.sum()==(500 if arm=='high' else 50); X=d['X'][rows].toarray(); wt=restored_weights(y) if arm=='weighted' else None
    if what=='pca':
        w=np.ones(len(X)) if wt is None else wt; w=w/w.sum(); X=X.astype(float); mu=w@X; E=(X-mu)*np.sqrt(w)[:,None]; P=eigh(E.T@E,subset_by_index=[1992,1999])[1].T; return dict(model='pca',fold=d['f'],seed=s,arm=arm,**judge(P,mu-(mu@P.T)@P,M.same))
    seed_all(s); m=TiedAE(2000,8,True); K=dict(best=np.inf,at=-1,W=None,b=None)
    def after(ep,W,b):
        if ep%2 and not QUICK: return
        e=fast.mse(d['V'],W,b)
        if e<K['best']: K.update(best=e,at=ep,W=W.copy(),b=b.copy())
    fast.train(X,m.W.detach().numpy(),m.b.detach().numpy(),s,EPOCHS,wt=wt,after=after); np.savez(FITS/f"f{d['f']}_s{s}_{arm}.npz",W=K['W'],b=K['b']); return dict(model='network',fold=d['f'],seed=s,arm=arm,best_epoch=K['at'],**judge(K['W'].astype(float),K['b'].astype(float),relu))
if __name__=='__main__':
    t0=time.time(); meta=np.load('framework_groundtruth_2026-12-04/stage3/prepared/metadata.npz'); lin=sparse.load_npz('framework_groundtruth_2026-12-04/stage3/prepared/log_cpm.npz').tocsr().astype(np.float64); np.expm1(lin.data,out=lin.data); lin.data/=100; assert np.allclose(np.asarray(lin[:100].sum(1)).ravel(),1e4,rtol=1e-3); log=lin.copy(); np.log1p(log.data,out=log.data); don=np.array([int(v[5:]) for v in meta['donor']]); lab=meta['cell_type'].astype(str); C.update(don=don,lab=lab); ids=pd.Index(meta['gene_id']); out=[]
    for f in ([0] if QUICK else range(4)):
        te,va=TEST[f],TEST[(f+1)%4]; tr=np.flatnonzero(~np.isin(don,te+va)); y=lab[tr]=='cDC2'; probe=np.concatenate([stratified_draw(tr[y],don,lab,100,46100+f),stratified_draw(tr[~y],don,lab,400,46200+f)]); rows=np.setdiff1d(tr,probe); y=lab[rows]=='cDC2'; gap=np.asarray(log[rows[y]].mean(0)).ravel()-np.asarray(log[rows[~y]].mean(0)).ravel(); top=np.argsort(-gap,kind='stable')[:20]
        score,ms,_=dispersion_scores(lin[rows]); g=np.sort(list(dict.fromkeys(list(map(int,top))+[int(j) for j in sorted(np.flatnonzero(np.isfinite(score)&(ms>0)),key=lambda j:(-score[j],ids[j]))]))[:2000]); X=log[:,g].astype(np.float32).tocsr(); t=np.sort(np.random.default_rng(50+f).permutation(rows)[:20000]); T=X[t].toarray().astype(float); m,U,A=M.programs(T); e_all=np.flatnonzero(np.isin(don,te)); e=np.sort(np.random.default_rng(5+f).permutation(e_all)[:6000]); E=X[e].toarray().astype(float); ST,SE=(T-m)@U,(E-m)@U; n=M.shuffle(SE,np.random.default_rng(1000+f)); v=np.flatnonzero(np.isin(don,va)); k=ST[lab[t]=='cDC2'].mean(0); o=np.argsort(-k)
        C['d']=dict(f=f,X=X,rows=rows,V=X[v].toarray(),T=T,E=E,ST=ST,SE=SE,m=m,U=U,shuffled=(E+(n-SE)@A.T,n),X5=X[probe],y5=lab[probe]=='cDC2',Xv=X[v],yv=lab[v]=='cDC2',Xt=X[e_all],yt=lab[e_all]=='cDC2',dt=don[e_all],donors=list(te))
        out.append(dict(model='setup',fold=f,test=list(te),validation=list(va),training=sorted(set(don[tr].tolist())),training_cells=len(rows),training_cdc2=int(y.sum()),test_cdc2=int((lab[e_all]=='cDC2').sum()),test_cells=len(e_all),markers=meta['gene_symbol'][top].tolist(),dendritic=int(o[0]),dendritic_scores=[float(k[o[0]]),float(k[o[1]])],cdc2_in_scored_cells=int((lab[e]=='cDC2').sum()),genes=len(g)))
        jobs=[('network',s,a) for s in SEEDS for a in ARMS]+[('pca',s,a) for s in SEEDS for a in ARMS]; print('fold',f,'ready',round(time.time()-t0),'s',out[-1],file=sys.stderr,flush=True)
        with mp.get_context('fork').Pool(6 if QUICK else 30) as pool: out+=pool.map(job,jobs,chunksize=1)
        print('fold',f,'done',round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(out,sys.stdout)
