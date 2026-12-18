"""Follow changes in detection on the same held-out cells at a validation-selected budget."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import hashlib,json,collections
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.metrics import average_precision_score
import torch
out=Path(__file__).resolve().parent
root=Path('reproduction_20261118/output/hao')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files={}
def load(p):
    files[str(p)]=sha(p)
    with np.load(p) as obj:return dict(obj)
meta=load(root/'metadata.npz')
p=root/'log_tcells.npz'
files[str(p)]=sha(p)
x=sparse.load_npz(p)
ci={c:i for i,c in enumerate(meta['cell_id'])}
gi={g:i for i,g in enumerate(meta['gene_id'])}
def classify(s,y):
    neg=np.sort(s[~y])[::-1]
    budget=len(neg)//100
    # Smallest observed score whose inclusive predictions have at most floor(m/100) false positives.
    vals=s[s>neg[budget]]
    threshold=float(vals.min()) if len(vals) else float(np.nextafter(s.max(),np.inf))
    fp=int(sum(neg>=threshold))
    assert fp<=budget and np.sum(neg>=neg[budget])>budget
    return threshold,fp,len(neg)
rows=[]
for f in range(4):
    folder=root/'rarity_mechanism'/f'fold{f}'
    split=load(folder/'split.npz')
    ids=load(root/'cell_tracking'/f'fold{f}/identities.npz')
    np.testing.assert_array_equal(ids['gene_id'],split['genes'])
    genes=np.array([gi[i] for i in split['genes']])
    test=np.array([ci[i] for i in split['test_cells']])
    val=np.array([ci[i] for i in split['validation_cells']])
    assert not set(meta['donor'][test])&set(meta['donor'][val])
    n=len(test)
    xx=x[np.r_[test,val]][:,genes].astype(float)
    y=meta['celltype.l2'][test]=='gdT'
    vy=meta['celltype.l2'][val]=='gdT'
    d=meta['donor'][test]
    for seed in range(3):
        all_det={}
        details={}
        for arm in ['high','low','weighted']:
            unit=folder/f'relu_{seed}_{arm}'
            pred=load(unit/'predictions_gdT_logistic.npz')
            np.testing.assert_array_equal(split['test_cells'],pred['cell_id'])
            np.testing.assert_array_equal(y,pred['y'])
            m=load(unit/'model_gdT_logistic.npz')
            sc=load(unit/'scale.npz')
            p=unit/'selected.pt'
            files[str(p)]=sha(p)
            w=torch.load(p,weights_only=True,map_location='cpu')['W'].numpy().astype(float)
            v=np.zeros(50)
            v[sc['variable']]=m['coef'].ravel()/sc['scale']
            intercept=m['intercept'].item()-v[sc['variable']]@sc['mean']
            # Collapse the two linear maps in gene space, independent of stored embeddings.
            beta=w.T@v
            coeff={'intact':beta}
            for label,cols in [('marker',ids['gdT_markers']),('control',ids['gdT_matched'])]:
                u=beta.copy()
                u[cols]=0
                coeff[label+'_inputs']=u
                projection=w[:,cols]@np.linalg.pinv(w[:,cols])
                coeff[label+'_span']=w.T@(v-projection@v)
            scores=xx@np.stack(list(coeff.values()),axis=1)+intercept
            np.testing.assert_allclose(expit(scores[:n,0]),pred['p'].ravel(),rtol=0,atol=2e-6)
            for key,s in zip(coeff,scores.T):
                cut,fp,neg=classify(s[n:],vy)
                det=s[:n]>=cut
                details[arm+'_'+key]=dict(validation_negative=neg,validation_fp=fp,cut_logit=cut,
                     test_fp=int(sum(det&~y)),test_negative=int(sum(~y)),detected=int(sum(det&y)),targets=int(sum(y)),
                     ap={str(a):float(average_precision_score(y[d==a],s[:n][d==a])) for a in np.unique(d)})
                all_det[arm+'_'+key]=det[y]
        # Eight possible within-cell detection histories (1=detected), in high, low, weighted order.
        patterns={}
        for key in coeff:
            block=np.stack([all_det[arm+'_'+key] for arm in ['high','low','weighted']],axis=1)
            patterns[key]=dict(collections.Counter(''.join(str(int(i)) for i in row) for row in block))
        recovered=all_det['high_intact']&~all_det['low_intact']&all_det['weighted_intact']
        retained={k:int(sum(recovered&all_det['weighted_'+k])) for k in coeff}
        rows.append(dict(fold=f,seed=seed,details=details,patterns=patterns,retained=retained))
        print('verified',f,seed,flush=True)
(out/'detection_results.json').write_text(json.dumps(dict(rows=rows,source_sha256=files,script_sha256=sha(Path(__file__))),indent=1)+'\n')
