"""Post-review, descriptive checkpoint checks on Hao. No fitting or test-set selection.
Run from the Jarvis project root via scripts/run_jarvis_python.sh. The script writes
a single aggregate JSON beside itself. Control models share the seed-zero draw.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import hashlib,json
import numpy as np
from scipy import sparse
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
X=sparse.load_npz(p)
ci={c:i for i,c in enumerate(meta['cell_id'])}
gi={g:i for i,g in enumerate(meta['gene_id'])}
refs=['CD8 TEM','all','CD4 CTL','MAIT']
def maa(x):return float(np.mean(x))
def avg(x,mask):return np.asarray(x[mask].mean(axis=0)).ravel()
def comp(labels,other):return (labels!='gdT') if other=='all' else (labels==other)
def stats(z,target,other):
    a=z[target]
    b=z[other]
    m=len(a)
    n=len(b)
    assert min(n,m)>1
    da=a.mean(0)-b.mean(0)
    ac=a-a.mean(0)
    bc=b-b.mean(0)
    cov=(ac.T@ac+bc.T@bc)/(m+n-2)
    eq=(ac.T@ac/(m-1)+bc.T@bc/(n-1))/2
    def md(v):
        h=np.linalg.solve(v,da)
        return float(da@h)
    return dict(n=[m,n],d2=md(cov),balanced=md(eq),cond=float(np.linalg.cond(cov)))
rows=[]
for f in range(4):
    folder=root/'rarity_mechanism'/f'fold{f}'
    split=load(folder/'split.npz')
    ids=load(root/'cell_tracking'/f'fold{f}'/'identities.npz')
    np.testing.assert_array_equal(split['genes'],ids['gene_id'])
    genes=np.array([gi[g] for g in split['genes']])
    symbols=meta['gene_symbol'][genes]
    panels=ids['gdT_markers']
    ctrls=ids['gdT_matched']
    assert symbols[panels].tolist()==['TRGV9','TRDV2','TRDC']
    j=panels[-1]
    train=split['training_cells']
    test=split['test_cells']
    n=len(test)
    cells=np.array([ci[v] for v in np.r_[test,train]])
    x=X[cells][:,genes].astype(float)
    labels=meta['celltype.l2'][cells]
    donors=meta['donor'][cells]
    istest=np.arange(len(cells))<n
    gd=labels=='gdT'
    assert not set(donors[istest])&set(donors[~istest])
    mu=avg(x,~istest)
    deltas={k:avg(x,gd&~istest)-avg(x,comp(labels,k)&~istest) for k in refs}
    xm=x[:,panels].toarray()
    dif=xm-avg(xm,(labels=='CD8 TEM')&~istest)
    y=xm[:,-1]
    obs=gd&istest&(y>0)
    td=np.unique(donors[istest])
    trd=np.unique(donors[~istest])
    sample_sets={}
    for seed in range(3):
        for c in ['high','low','weighted']:
            sample=load(folder/f'sample_{seed}_{c}.npz')
            fitted=np.isin(cells,[ci[v] for v in sample['cell_id']])
            assert not any(istest&fitted) and sum(fitted)==10000 and sum(fitted&gd)==(500 if c=='high' else 50)
            sample_sets[seed,c]=fitted
            if c=='weighted':np.testing.assert_array_equal(fitted,sample_sets[seed,'low'])
            if c=='low':assert np.all(sample_sets[seed,'high'][gd&fitted])
            sets={'fitted':gd&fitted,'unused':gd&~fitted&~istest,'test':gd&istest,'CD8 TEM':(labels=='CD8 TEM')&istest}
            group_masks={k:[m&(donors==d) for d in (td if k in ('test','CD8 TEM') else trd)] for k,m in sets.items()}
            assert all(v.any() for a in group_masks.values() for v in a)
            group_mu={k:np.mean([avg(x,m) for m in v],axis=0) for k,v in group_masks.items()}
            if seed==0:pc=load(folder/f'linear_0_{c}'/'pca_reference.npz')
            for model in (['relu','linear','pca'] if seed==0 else ['relu']):
                unit=folder/f'{model}_{seed}_{c}'
                if model=='pca':
                    w=pc['components'].astype(float)
                    b=pc['mean']-w.T@(w@pc['mean'])
                else:
                    path=unit/'selected.pt'
                    files[str(path)]=sha(path)
                    state=torch.load(path,map_location='cpu',weights_only=True)
                    w=state['W'].numpy().astype(float)
                    b=state['b'].numpy().astype(float)
                assert w.shape==(50,len(genes))
                gram=w@w.T
                q=np.linalg.qr(w.T)[0]
                leverage=np.sum(q*q,axis=1)
                np.testing.assert_allclose(leverage.sum(),50,rtol=1e-9)
                z=x@w.T
                vals=(z@w[:,panels])+b[panels]
                pre=vals[:,-1]
                pred=np.maximum(0,vals) if model=='relu' else vals
                row=dict(seed=seed,fold=f,condition=c,model=model,g=len(genes),
                         leverage=leverage[panels].tolist(),control=leverage[ctrls].tolist(),
                         singular=np.sqrt(np.linalg.eigvalsh(gram)).tolist(),position={},gate={},ap={})
                if seed==0:
                    row['principal_angles']=np.degrees(np.arccos(np.clip(np.linalg.svd(q.T@pc['components'].T,compute_uv=False),0,1))).tolist()
                if model!='pca':
                    saved=load(unit/'marker_predictions.npz')
                    np.testing.assert_array_equal(saved['cell_id'],test)
                    np.testing.assert_allclose(saved['prediction'][:,-3:],pred[:n],atol=1e-5)
                    for family in ['logistic','MLP']:
                        logits=load(unit/f'predictions_gdT_{family}.npz')
                        np.testing.assert_array_equal(logits['cell_id'],test)
                        np.testing.assert_array_equal(logits['y'],gd[:n])
                        row['ap'][family]=[float(average_precision_score(gd[:n][donors[:n]==d],logits['p'].ravel()[donors[:n]==d])) for d in td]
                frac=np.sum((dif[gd&istest]@q[panels])**2,axis=1)/np.sum(dif[gd&istest]**2,axis=1)
                row['fractions']=[maa(frac[donors[gd&istest]==d]) for d in td]
                for k,delta in deltas.items():
                    beta=np.linalg.solve(gram,w@delta)
                    proj=w.T@beta
                    np.testing.assert_allclose(proj,q@(q.T@delta),atol=1e-9)
                    frac2=float(proj@proj/(delta@delta))
                    loadings=z[:n]@beta/(delta@delta)
                    per=[]
                    for d in td:
                        a=(donors[:n]==d)&gd[:n]
                        m=(donors[:n]==d)&comp(labels[:n],k)
                        stats1=stats(z[:n],a,m)
                        stats1.update(donor=str(d),gap=maa(loadings[a])-maa(loadings[m]))
                        per.append(stats1)
                    row['position'][k]=dict(fit_squared=frac2,test=per)
                # A single mean is shared by all models in a fold. Include W^T W applied to it in the offset.
                v=w.T@w[:,j]
                offset=float(mu@v+b[j])
                own=(y-mu[j])*v[j]
                cross=pre-offset-own
                np.testing.assert_allclose(cross,(x@v-mu@v)-own,atol=1e-8)
                row['offset']=offset
                for name,masks in group_masks.items():
                    gs=[]
                    for mask in masks:
                        pos=mask&(y>0)
                        gs.append(dict(donor=str(donors[mask][0]),n=int(sum(mask)),zero=maa(pred[mask,-1]==0),
                           mse=maa((pred[mask,-1]-y[mask])**2),panel_mse=maa((pred[mask]-xm[mask])**2),
                           own=maa(own[mask]),other=maa(cross[mask]),pre=maa(pre[mask]),
                           own_var=float(own[mask].var()),other_var=float(cross[mask].var()),
                           zero_measured=int(sum(pos&(pred[:,-1]==0))),measured=int(sum(pos)),
                           on=int(sum(mask&(pred[:,-1]>0)))))
                    g=row['gate'][name]=dict(by_donor=gs,**{key:maa([r[key] for r in gs]) for key in ['zero','mse','panel_mse','own','other','pre','own_var','other_var']})
                    np.testing.assert_allclose(offset+g['own']+g['other'],g['pre'],atol=1e-8)
                # Rank terms by the training-donor fitted-to-unused change only. Validate the same terms on test donors.
                row['changes']={}
                for nm in ('unused','test'):
                    vec=(group_mu[nm]-group_mu['fitted'])*v
                    np.testing.assert_allclose(vec.sum(),row['gate'][nm]['pre']-row['gate']['fitted']['pre'],atol=1e-8)
                    vec[j]=0
                    if nm=='unused':top=np.argsort(vec)[:5]
                    row['changes'][nm]=dict(negative=int(sum(vec<0)),total=float(vec.sum()),top=symbols[top].tolist(),
                                            contributions=vec[top].tolist(),top_sum=float(vec[top].sum()))
                rows.append(row)
                print(f,seed,c,model,flush=True)
assert len(rows)==60
(out/'review_results.json').write_text(json.dumps(dict(rows=rows,script_sha256=sha(Path(__file__)),source_sha256=files),allow_nan=False,indent=1)+'\n')
