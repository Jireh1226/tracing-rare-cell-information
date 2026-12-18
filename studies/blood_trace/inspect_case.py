"""Replay the fixed viewer examples, reference activations and two held-out decisions."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import hashlib,json
import numpy as np
from scipy import sparse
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
labels=meta['celltype.l2']
donors=meta['donor']
pp=out/'paired_results.json'
files[pp.name]=sha(pp)
paired=json.loads(pp.read_text())['rows']
rows=[]
for fold in range(4):
    folder=root/'rarity_mechanism'/f'fold{fold}'
    split=load(folder/'split.npz')
    genes=np.array([gi[i] for i in split['genes']])
    j=np.flatnonzero(meta['gene_symbol'][genes]=='TRDC').item()
    test=np.array([ci[i] for i in split['test_cells']])
    test=test[np.isin(labels[test],['gdT','CD8 TEM'])]
    train=np.array([ci[i] for i in split['training_cells']])
    assert not set(donors[test])&set(donors[train])
    all_mu=np.asarray(x[train][:,genes].astype(float).mean(0)).ravel()
    train=train[np.isin(labels[train],['gdT','CD8 TEM'])]
    ix=np.r_[test,train]
    xx=x[ix][:,genes].astype(float)
    n=len(test)
    g=labels[test]=='gdT'
    gg=labels[train]=='gdT'
    gene=xx[:n,j].toarray().ravel()
    positive=g&(gene>0)
    example=int(np.flatnonzero(positive)[0]) # first measured target, no score selection
    mu=np.asarray(xx[n:].mean(axis=0)).ravel()
    center_cd=np.asarray(xx[n:][~gg].mean(axis=0)).ravel()
    delta=np.asarray(xx[n:][gg].mean(axis=0)).ravel()-center_cd
    xx_case=xx[example].toarray().ravel()
    for setting,seed,c in [('frequency',s,c) for s in range(3) for c in ['high','low','weighted']]+[('decoder',0,c) for c in ['low','weighted']]:
        if setting=='frequency':
            p=folder/f'relu_{seed}_{c}'/'selected.pt'
            files[str(p)]=sha(p)
            fit={k:v.numpy() for k,v in torch.load(p,weights_only=True,map_location='cpu').items()}
        else:fit=load(Path('claude_review_20261118/out/models_large')/f'fold{fold}_relu_{c}.npz')
        w=fit['W'].astype(float)
        bias=float(fit['b'][j])
        v=w[:,j]
        z=w@xx_case
        ref=w@mu
        pre=float(z@v+bias)
        remaining=pre+(ref-z)*v
        offset=float((w@all_mu)@v+bias)
        own=float((xx_case[j]-all_mu[j])*(v@v))
        other=float((xx_case-all_mu)@(w.T@v)-own)
        np.testing.assert_allclose(offset+own+other,pre,atol=1e-9)
        results=dict(centered=dict(offset=offset,own=own,other=other),fold=fold,seed=seed,condition=c,setting=setting,
                     mean=ref.tolist(),pre=pre,ablate=remaining.tolist())
        if setting=='frequency':
            matched=next(r for r in paired if r['seed']==seed and r['fold']==fold)['details'][c]
            results['position']=float((z-w@center_cd)@np.linalg.solve(w@w.T,w@delta)/(delta@delta))
            scores={}
            sc=load(p.parent/'scale.npz')
            xscaled=(z[sc['variable']]-sc['mean'])/sc['scale']
            for fam in ['logistic','MLP']:
                unit=p.parent
                forecast=load(unit/f'predictions_gdT_{fam}.npz')
                ix=np.flatnonzero(forecast['cell_id']==meta['cell_id'][test[example]]).item()
                assert forecast['y'][ix]==1
                if fam=='logistic':
                    clf=load(unit/'model_gdT_logistic.npz')
                    value=xscaled@clf['coef'].ravel()+clf['intercept'].item()
                else:
                    path=unit/'model_gdT_MLP.pt'
                    files[str(path)]=sha(path)
                    nn=torch.load(path,map_location='cpu',weights_only=True)
                    h=np.maximum(0,xscaled@nn['0.weight'].numpy().T+nn['0.bias'].numpy())
                    value=h@nn['2.weight'].numpy().ravel()+nn['2.bias'].item()
                np.testing.assert_allclose(1/(1+np.exp(-value)),forecast['p'].ravel()[ix],atol=1e-4)
                neg=forecast['p'].ravel()[(forecast['y']==0)&(forecast['donor']==forecast['donor'][ix])]
                rank=float(np.mean(neg<forecast['p'].ravel()[ix])+.5*np.mean(neg==forecast['p'].ravel()[ix]))
                scores[fam]=dict(rank=rank,detected=bool(value>=matched[fam]['cut']))
            results['classification']=scores
        rows.append(results)
    print(fold,flush=True)
assert len(rows)==44
(out/'case_results.json').write_text(json.dumps(dict(rows=rows,source_sha256=files,script_sha256=sha(Path(__file__))),allow_nan=False,indent=1)+'\n')

