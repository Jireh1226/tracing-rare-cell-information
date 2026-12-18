# Read-only reviewer recalculation from saved data/manifests/checkpoints. Writes nothing. CPU only.
import json, numpy as np, pandas as pd, warnings
from scipy import sparse
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
warnings.filterwarnings('ignore')
obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
labels=obs.AuthorCellType.to_numpy(); donors=obs.donor_id.to_numpy()
print('n cells',len(labels)); vc=pd.Series(labels).value_counts(); print(vc.head(25).to_string()); print('n types',len(vc))
def pca(x,width,w=None):
    x=x.astype(np.float64); w=np.ones(len(x)) if w is None else w
    mu=np.average(x,axis=0,weights=w); c=x-mu; cov=(c.T*w)@c/w.sum()
    vals,vecs=eigh(cov,subset_by_index=[x.shape[1]-width,x.shape[1]-1]); W=vecs[:,::-1].T.copy(); b=mu-(mu@W.T)@W
    return W,b
def probe_ap(Z,probe,val,test_by_donor,target,related):
    mu=Z[probe].mean(0); sd=Z[probe].std(0); sd[sd<1e-6]=1; Zs=(Z-mu)/sd
    best=-1; bm=None
    for C in np.logspace(-4,4,9):
        m=LogisticRegression(C=float(C),solver='lbfgs',max_iter=5000,tol=1e-6).fit(Zs[probe],target[probe].astype(int))
        vr=val[related[val]]; ap=average_precision_score(target[vr],m.decision_function(Zs[vr]))
        if ap>best: best,bm=ap,m
    out=[]
    for rows in test_by_donor:
        rr=rows[related[rows]]; out.append(average_precision_score(target[rr],bm.decision_function(Zs[rr])))
    return best,float(np.mean(out))
target=labels=='cDC2'; related=np.isin(labels,['cDC2','Pre-cDC'])
summ=[]; e10=[]; e9=[]
for f in range(3):
    folder=f'data/processed/fold_{f}'
    X=sparse.load_npz(folder+'/expression_log1p.npz').tocsr()
    man=json.load(open(folder+'/manifest.json')); S=np.array(man['panel_local']['cDC2']); B=np.array(man['panel_local']['Pre-cDC'])
    genes=pd.read_csv(folder+'/genes.csv',index_col=0); sym=genes.gene_symbols.astype(str).to_numpy()
    parts=np.load(folder+'/partitions.npz'); probe,val,test,train=parts['probe'],parts['validation'],parts['test'],parts['train']
    refmean=np.load(folder+'/training_reference_mean.npy')
    test_by_donor=[test[donors[test]==d] for d in man['test_donors']]
    # E9: class-mean reference predictors for the retention score, evaluated on held-out cDC2 cells
    tr_lab=labels[train]
    def cmean(mask): return np.asarray(X[train[mask]][:,S].mean(0)).ravel()
    big=[l for l in pd.Series(tr_lab).value_counts().index[:40]]
    cand={'all-cell mean (study baseline)':refmean[S],'cDC2 train mean (oracle label)':cmean(tr_lab=='cDC2'),'Pre-cDC train mean':cmean(tr_lab=='Pre-cDC')}
    for l in big:
        if any(k in l for k in ['Mono','cDC1','pDC','MDP','Macro']): cand[l+' train mean']=cmean(tr_lab==l)
    for name,pred in cand.items():
        sc=[]
        for rows in test_by_donor:
            r=rows[target[rows]]; T=X[r][:,S].toarray(); sc.append(1-((T-pred)**2).mean()/((T-refmean[S])**2).mean())
        e9.append((f,name,float(np.mean(sc))))
    for s in range(5):
        sm=np.load(folder+f'/samples_seed_{s}.npz'); hi,lo,wts=sm['high'],sm['low'],sm['weights']
        stats={}
        for nm,idx in [('high',hi),('low',lo)]:
            Xp=X[idx][:,S].toarray().astype(np.float64); isT=target[idx]
            mu=Xp.mean(0); ss=((Xp-mu)**2)
            stats[nm]=dict(det=(Xp>0).mean(0), var=Xp.var(0), ssT=ss[isT].sum(0)/ss.sum(0), detT=((Xp>0)&isT[:,None]).sum(0)/np.maximum((Xp>0).sum(0),1), mean=mu)
        summ.append((f,s,stats))
        if f==0 and s==0:
            print('\nFold 0 seed 0, cDC2 marker genes in the 20,000-cell training pools')
            print('%-10s det@5%% det@0.5%% | var ratio (0.5%%/5%%) | cDC2 share of gene sum-of-squares @5%% @0.5%% | cDC2 share of expressing cells @5%% @0.5%%'%'gene')
            for j in range(len(S)):
                print('%-10s %.3f  %.3f   | %.3f | %.3f  %.3f | %.3f  %.3f'%(sym[S[j]],stats['high']['det'][j],stats['low']['det'][j],stats['low']['var'][j]/stats['high']['var'][j],stats['high']['ssT'][j],stats['low']['ssT'][j],stats['high']['detT'][j],stats['low']['detT'][j]))
            pl=pd.Series(labels[lo]).value_counts(); print('\nlow pool composition top 15:'); print(pl.head(15).to_string())
        # E10: exact PCA arms incl. a 0%-target arm (low pool minus its 100 cDC2 cells); width 8
        arms={'5%':(hi,None),'0.5%':(lo,None),'0.5% weighted':(lo,wts),'0% (low pool minus cDC2)':(lo[~target[lo]],None)}
        for nm,(idx,w) in arms.items():
            W,b=pca(X[idx].toarray(),8,w)
            lev=np.einsum('ij,ij->j',W,W)
            rets=[];
            for rows in test_by_donor:
                r=rows[target[rows]]; xr=X[r].toarray().astype(np.float64); pred=(xr@W.T)@W[:,S]+b[S]; T=xr[:,S]
                rets.append(1-((pred-T)**2).mean()/((T-refmean[S])**2).mean())
            rv=val[target[val]]; xr=X[rv].toarray().astype(np.float64); pred=(xr@W.T)@W[:,S]+b[S]; T=xr[:,S]
            retv=1-((pred-T)**2).mean()/((T-refmean[S])**2).mean()
            Z=np.asarray(X@W.T.astype(np.float32))
            apv,apt=probe_ap(Z,probe,val,test_by_donor,target,related)
            e10.append((f,s,nm,lev[S].mean(),lev[B].mean(),float(np.mean(rets)),float(retv),apv,apt))
print('\nE1 summary over 3 folds x 5 seeds (mean over 20 markers, then over pools):')
for key in ['det','var','ssT','detT']:
    h=np.mean([st['high'][key].mean() for _,_,st in summ]); l=np.mean([st['low'][key].mean() for _,_,st in summ]); print(key,'high %.4f low %.4f ratio %.3f'%(h,l,l/h))
r=np.array([np.median(st['low']['det']/st['high']['det']) for _,_,st in summ]); print('median over markers of detection ratio low/high: %.3f (range %.3f-%.3f)'%(r.mean(),r.min(),r.max()))
r=np.array([np.median(st['low']['var']/st['high']['var']) for _,_,st in summ]); print('median over markers of variance ratio low/high: %.3f'%r.mean())
print('\nE9 reference predictors for target-marker retention score on held-out cDC2 cells (mean over test donors), by fold:')
df=pd.DataFrame(e9,columns=['fold','predictor','score']); print(df.pivot_table(index='predictor',columns='fold',values='score').round(3).to_string())
print('\nE10 exact PCA width 8 (reviewer exploratory; closed-form, no training):')
df=pd.DataFrame(e10,columns=['fold','seed','arm','lev_cDC2markers','lev_PreMarkers','retention_test','retention_val','linAP_val','linAP_test'])
print(df.groupby('arm')[['lev_cDC2markers','lev_PreMarkers','retention_test','retention_val','linAP_val','linAP_test']].mean().round(4).to_string())
print(df.groupby(['arm','fold'])[['lev_cDC2markers','retention_test','retention_val','linAP_val','linAP_test']].mean().round(4).to_string())
