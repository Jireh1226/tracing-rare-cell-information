# Question 3. Five settings that differ between the two marrow studies, in every combination. Each network is trained once for 400 epochs;
# the stopping rule and the marker set are applied to it afterwards. Donors and genes follow each study's own description.
import os, sys
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']: os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'; sys.dont_write_bytecode=True
import json, time, multiprocessing as mp, numpy as np, pandas as pd, torch
from pathlib import Path
from scipy import sparse
sys.path[:0]=[str(Path('scripts').resolve()),str(Path('open_questions_20261215').resolve())]; import fast
from study_core import TiedAE, seed_all, squared_loss, paired_draws, restored_weights, stratified_draw, dimensionality
from prepare_data import normalize, dispersion_scores, marker_panels
torch.set_num_threads(1); QUICK=os.environ.get('QUICK')=='1'; SEEDS=range(10000,10001 if QUICK else 10012); EPOCHS=4 if QUICK else 400; FIXED=2 if QUICK else 150; ARMS=['high','low','weighted']; I={}
DONORS=dict(forty=[([1,2,4,5],[6]),([2,3,4,5,7],[8]),([3,6,7,8],[1])],five=[([2,4,5,6],[1]),([3,4,5,7,8],[2]),([3,6,7,8],[1])])
def job(a):
    f,split,genes,start,s,arm=a; d=I[f,split,genes]; dr=paired_draws(d['rows'],I['don'],I['lab'],20000,s+1000*f); rows=dr['high' if arm=='high' else 'low']; x,v=d['X'][rows].toarray(),d['X'][d['val']].toarray()
    wt=restored_weights(I['lab'][rows]=='cDC2') if arm=='weighted' else None; seed_all(s); m=TiedAE(2000,8,True); W,b=m.W.detach().numpy().copy(),m.b.detach().numpy().copy(); K=dict(best=np.inf,keep=None,at=-1,fixed=None)
    if start=='xavier': W=W*np.float32((2/2008)**.5*2000**.5); b=d['mean'].astype(np.float32)
    def after(ep,W,b):
        e=fast.mse(v,W,b)
        if e<K['best']: K.update(best=e,keep=W.copy(),at=ep)
        if ep==FIXED: K['fixed']=W.copy()
    fast.train(x,W,b,s,EPOCHS,wt=wt,after=after); fixed,keep,at=K['fixed'],K['keep'],K['at']
    out=dict(fold=f,donors=split,genes=genes,start=start,seed=s,arm=arm,best_epoch=at)
    for stop,W in [('fixed',fixed),('best',keep)]:
        D,n=dimensionality(W); G=(W.astype(float).T@W.astype(float))
        for p in ['others','precursors','specific']: j=d['panels'][p]; out[stop+'_'+p]=dict(A=float(D[j].mean()),length2=float((n[j]**2).mean()),overlap=float(np.mean((np.square(G[j]).sum(1)-n[j]**4)/np.maximum(n[j]**2,1e-30))))
    if (split,genes,start)==('forty','dispersion','normal'):
        D,_=dimensionality(np.load(f'primary_resolution_2026-11-15/fits/f{f}_s{s}_d8_{arm}_relu/selected.npz')['W']); out['saved_A']={p:float(D[d['panels'][p]].mean()) for p in d['panels']}
    return out
def inputs(raw,lin,log,genes,lab,don):
    out=[]; sym=genes.gene_symbols.fillna('').astype(str).to_numpy(); mean=lambda r: np.asarray(log[r].mean(0)).ravel()
    for split in DONORS:
        for f in range(3):
            tr,va=[[f'HCA_BM_BM{i}' for i in q] for q in DONORS[split][f]]; rows=np.flatnonzero(np.isin(don,tr)); val=np.flatnonzero(np.isin(don,va))
            if split=='forty': p=np.load(f'data/processed/fold_{f}/partitions.npz'); rows=p['train']; assert np.array_equal(val,p['validation'])
            else:
                of=lambda m: rows[m[rows]]; probe=np.concatenate([stratified_draw(of(lab=='cDC2'),don,lab,100,45100+f),stratified_draw(of(lab=='Pre-cDC'),don,lab,100,45200+f),stratified_draw(of(~np.isin(lab,['cDC2','Pre-cDC'])),don,lab,300,45300+f)]); rows=np.setdiff1d(rows,probe)
            def against_all(t): y=lab[rows]==t; return np.argsort(-(mean(rows[y])-mean(rows[~y])),kind='stable')[:20]
            S=against_all('cDC2'); pan,_=marker_panels(log,rows,don,lab,genes,tr); P=np.array(pan['cDC2']['indices']); L=log[rows]; mu=np.asarray(L.mean(0)).ravel(); var=np.asarray(L.multiply(L).mean(0)).ravel()-mu**2; c,m14,c1=[mean(rows[lab[rows]==t]) for t in ['cDC2','CD14 Mono','cDC1']]
            for how in ['dispersion','variance']:
                if how=='dispersion': score,ms,_=dispersion_scores(lin[rows]); rank=sorted(np.flatnonzero(np.isfinite(score)&(ms>0)),key=lambda j:(-score[j],str(genes.index[j]))); first=list(P)+pan['Pre-cDC']['indices']
                else: rank=np.argsort(-var,kind='stable'); first=list(S)+list(against_all('Pre-cDC'))
                g=np.sort(list(dict.fromkeys(list(map(int,first))+list(map(int,rank))))[:2000]); at={int(j):i for i,j in enumerate(g)}; here=lambda q:[at[int(j)] for j in q if int(j) in at]; spec=[j for j in g if c[j]-m14[j]>=.5 and c[j]-c1[j]>=.5]
                if split=='forty' and how=='dispersion': assert genes.index[g].tolist()==json.loads(Path(f'data/processed/fold_{f}/manifest.json').read_text())['gene_ids']
                I[f,split,how]=dict(X=log[:,g].astype(np.float32).tocsr(),rows=rows,val=val,mean=mu[g],panels=dict(others=here(S),precursors=here(P),specific=here(spec)))
                out.append(dict(input=[f,split,how],training_cells=len(rows),cdc2=int((lab[rows]=='cDC2').sum()),others_panel=[str(sym[j])+('' if int(j) in at else '*') for j in S],precursors_panel=[str(sym[j])+('' if int(j) in at else '*') for j in P],specific=[str(sym[j]) for j in spec],in_study_input=len(set(g)&set(np.flatnonzero(np.isin(genes.index,json.loads(Path(f'data/processed/fold_{f}/manifest.json').read_text())['gene_ids']))))))
    return out
if __name__=='__main__':
    t0=time.time(); obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False); genes=pd.read_csv('data/raw/gene_metadata.csv.gz',index_col=0); raw=sparse.load_npz('data/raw/hca_counts.npz').tocsr(); lin=normalize(raw).tocsr(); log=lin.copy(); np.log1p(log.data,out=log.data); lab,don=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy(); I.update(lab=lab,don=don); info=inputs(raw,lin,log,genes,lab,don); del raw,lin,log
    print('inputs ready',round(time.time()-t0),'s',file=sys.stderr,flush=True)
    jobs=[(f,sp,ge,st,s,a) for s in SEEDS for f in range(3) for sp in DONORS for ge in ['dispersion','variance'] for st in ['normal','xavier'] for a in ARMS]; out=[]
    if QUICK: jobs=jobs[:24]
    with mp.get_context('fork').Pool(8 if QUICK else 64) as pool:
        for r in pool.imap_unordered(job,jobs,chunksize=1):
            out.append(r)
            if len(out)%96==0: print(len(out),'of',len(jobs),round(time.time()-t0),'s',file=sys.stderr,flush=True)
    json.dump(dict(inputs=info,fits=out),sys.stdout)
