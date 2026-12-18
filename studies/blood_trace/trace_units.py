"""Inspect signed latent activations, training-selected coordinates, TRDC gates and exact rotations."""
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
    train=train[np.isin(labels[train],['gdT','CD8 TEM'])]
    ix=np.r_[test,train]
    xx=x[ix][:,genes].astype(float)
    n=len(test)
    g=labels[test]=='gdT'
    gg=labels[train]=='gdT'
    gene=xx[:n,j].toarray().ravel()
    positive=g&(gene>0)
    example=int(np.flatnonzero(positive)[0]) # first measured target, no score selection
    for setting,seed,c in [('frequency',s,c) for s in range(3) for c in ['high','low','weighted']]+[('decoder',0,c) for c in ['low','weighted']]:
        if setting=='frequency':
            p=folder/f'relu_{seed}_{c}'/'selected.pt'
            files[str(p)]=sha(p)
            fit={k:v.numpy() for k,v in torch.load(p,weights_only=True,map_location='cpu').items()}
        else:fit=load(Path('claude_review_20261118/out/models_large')/f'fold{fold}_relu_{c}.npz')
        w=fit['W'].astype(float)
        bias=float(fit['b'][j])
        v=w[:,j]
        z=xx@w.T
        trainz=z[n:]
        testz=z[:n]
        scale=trainz.std(0)
        center=trainz.mean(0)
        assert scale.min()>0
        std=(testz-center)/scale
        gap=(trainz[gg].mean(0)-trainz[~gg].mean(0))/scale
        top=int(abs(gap).argmax())
        strength=((trainz[gg].mean(0)-center)*v)
        effect=int(abs(strength).argmax())
        own=gene*(v@v)
        logits=testz@v+bias
        other=logits-bias-own
        positive_open=(logits>0)&positive
        change=(center-testz)*v
        ablated=logits[:,None]+change
        # Full rotation of all decoder weights is exactly equivalent. Check every gene on a subset.
        unit=v/np.linalg.norm(v)
        e=np.eye(50)[0]-unit
        rot=np.eye(50)-2*np.outer(e,e)/(e@e)
        wz=rot@w
        zr=testz@rot.T
        np.testing.assert_allclose(wz[:,j][1:],0,atol=1e-11)
        err=float(np.max(abs(zr[:20]@wz-testz[:20]@w)))
        np.testing.assert_allclose(zr@wz[:,j]+bias,logits,atol=1e-9)
        assert err<1e-9
        aligned=logits-(testz-center)@v
        np.testing.assert_allclose(aligned,center@v+bias,atol=1e-9)
        mask=positive
        def sample(a):return np.asarray(a).tolist()
        # The direction in feature space is W_TRDC. Decode its dot product with z.
        def gate(m):
            return dict(n=int(m.sum()),on=int(sum(logits[m]>0)),off=int(sum(logits[m]<=0)),
                own=float(own[m].mean()),other=float(other[m].mean()),bias=bias,
                isolated_positive=int(sum((own[m]+bias)>0)),
                mean_pre=float(logits[m].mean()),target_above=sample((std[m]>0).mean(0)),
                target_mean=sample(std[m].mean(0)),
                off_to_on=sample(((logits[m,None]<=0)&(ablated[m]>0)).sum(0)),
                on_to_off=sample(((logits[m,None]>0)&(ablated[m]<=0)).sum(0)),
                on_after=sample((ablated[m]>0).sum(0)))
        gate_info={str(d):gate(mask&(donors[test]==d)) for d in np.unique(donors[test])}
        example_rec=dict(measured=float(gene[example]),activation=sample(testz[example]),standardized=sample(std[example]),
                    contributions=sample(testz[example]*v),own=float(own[example]),other=float(other[example]),bias=bias,
                    preactivation=float(logits[example]),output=float(max(0,logits[example])))
        assert abs(sum(example_rec['contributions'])+bias-example_rec['preactivation'])<1e-8
        rows.append(dict(fold=fold,seed=seed,condition=c,setting=setting,example=example_rec,by_donor=gate_info,
              n_target=int(g.sum()),n_comparison=int((~g).sum()),test_target=sample(std[g].mean(0)),test_other=sample(std[~g].mean(0)),
              test_above=sample((std[g]>0).mean(0)),other_above=sample((std[~g]>0).mean(0)),train_gap=sample(gap),
              trdc_weights=sample(v),top_contrast=top,top_contribution=effect,measured=gate(mask),
              all_target_on=int(sum(logits[g]>0)),comparison_on=int(sum(logits[~g]>0)),
              original_max_share=float(max(v*v)/(v@v)),aligned_share=float(wz[0,j]**2/(v@v)),rotation_max_error=err))
        print(setting,fold,seed,c,flush=True)
assert len(rows)==44
(out/'activation_results.json').write_text(json.dumps(dict(rows=rows,source_sha256=files,script_sha256=sha(Path(__file__))),indent=1)+'\n')
