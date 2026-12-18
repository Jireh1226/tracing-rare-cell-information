"""Post hoc checks. Rank units only on reserved cells of training donors.
Cross-check per-unit ablations on test donors by rebuilding the altered activations.
"""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='2'
import json,hashlib
from pathlib import Path
from scipy import sparse
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
out=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
rows=json.loads((out/'observed.json').read_text())['rows']
by={(r['fold'],r['seed'],r['arm'],r['donor']):r for r in rows if r['model']=='hidden' and r['epoch']==100}
df=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
lab,dn=df.AuthorCellType.to_numpy(),df.donor_id.to_numpy()
def evaluate(h,targets,center):
    pred=np.maximum(h@wcols+b,0)
    base=((pred-targets)**2).mean(0)
    delta=[]
    for j in range(8):
        hc=h.copy()
        hc[:,j]=center[j]
        delta.append((((np.maximum(hc@wcols+b,0)-targets)**2).mean(0)-base).mean())
    return np.array(delta)
def share(d):
    d=d.clip(0)
    assert d.sum()>0
    return d/d.sum()
extra=[]
for f in range(3):
    folder=Path('data/processed')/f'fold_{f}'
    m=json.loads((folder/'manifest.json').read_text())
    data=sparse.load_npz(folder/'expression_log1p.npz').astype(np.float64)
    idx=np.load(folder/'partitions.npz')
    probe=idx['probe']
    x=data[probe].toarray()
    cols=[m['panel_local'][k] for k in ['cDC2','Pre-cDC']]
    sel=[lab[probe]==k for k in ['cDC2','Pre-cDC']]
    assert all(g.sum()==100 for g in sel)
    t=idx['test']
    t=t[np.isin(lab[t],['cDC2','Pre-cDC'])]
    test=data[t].toarray()
    for seed in range(10000,10005):
        sample=np.load(Path('primary_resolution_2026-11-15')/'samples'/f'f{f}_s{seed}.npz')
        for a in ['high','low','weighted']:
            p=out/'fits'/f'f{f}_s{seed}_d8_{a}_relu'/'checkpoint_0100.npz'
            par=np.load(p)
            W,B=par['W'].astype(float),par['b'].astype(float)
            h=lambda v:np.maximum(v@W.T,0)
            center=h(data[sample[a]]).mean(0)
            # Use the same reference cells across the three conditions.
            common=h(data[sample['high']]).mean(0)
            probe_h=h(x)
            scaler=StandardScaler().fit(probe_h)
            clf=LogisticRegression(C=1.,tol=1e-7,max_iter=4000,solver='lbfgs').fit(scaler.transform(probe_h),sel[0])
            train=[]
            for l,g in enumerate(sel):
                wcols,b=W[:,cols[l]],B[cols[l]]
                train.append(share(evaluate(probe_h[g],x[g][:,cols[l]],center)))
            i,j=[int(v.argmax()) for v in train]
            for d,donor in enumerate(m['test_donors']):
                donor_id=f*3+d if f<2 else d+5
                rec=by[f,seed,a,donor_id]
                assert rec['fit']==sha(p)
                r=dn[t]==donor
                yy=lab[t[r]]=='cDC2'
                ht=h(test[r])
                testshares=[]
                commonshares=[]
                for l,g in enumerate([yy,~yy]):
                    wcols,b=W[:,cols[l]],B[cols[l]]
                    tt=test[r][g][:,cols[l]]
                    y=evaluate(ht[g],tt,center)
                    old=rec[['target','precursor'][l]]
                    np.testing.assert_allclose(y,old['mean'],atol=1e-10)
                    np.testing.assert_allclose(evaluate(ht[g],tt,center*0),old['zero'],atol=1e-10)
                    np.testing.assert_allclose((ht[g]>0).mean(0),old['rates'])
                    testshares.append(share(y))
                    commonshares.append(share(evaluate(ht[g],tt,common)))
                c,p0=testshares
                pred=clf.decision_function(scaler.transform(ht))
                change=pred-(ht[:,i]-center[i])*clf.coef_[0,i]/scaler.scale_[i]
                drop=rec['ap']-average_precision_score(yy,change)
                np.testing.assert_allclose(drop,rec['lost_AP'][i],atol=1e-8)
                extra.append(dict(seed=seed,fold=f,donor=donor_id,arm=a,pick_target=i,pick_precursor=j,
                    matched_top=int(i==j),test_matched_top=int(c.argmax()==p0.argmax()),
                    c_own=c[i],c_other=c[j],p_own=p0[j],p_other=p0[i],
                    effective_c=1/(c@c),effective_p=1/(p0@p0),
                    max_c=max(c),max_p=max(p0),apdrop=float(drop),trainmatch_c=int(i==c.argmax()),
                    trainmatch_p=int(j==p0.argmax()),fixedref=np.minimum(*commonshares).sum()))
assert len(extra)==120
(out/'extra.json').write_text(json.dumps(dict(script=sha(Path(__file__)),data=sha(out/'observed.json'),rows=extra)))
