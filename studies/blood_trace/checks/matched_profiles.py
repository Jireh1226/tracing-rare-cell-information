"""Follow the 50 retained, 450 omitted, unused and held-out profiles. No fitting."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import json, hashlib
import numpy as np
import torch
from scipy import sparse
from scipy.special import expit
here=Path(__file__).resolve().parent
root=Path('reproduction_20261118/output/hao')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files={}
def read(p):
    files[str(p)]=sha(p)
    with np.load(p) as o:return dict(o)
meta=read(root/'metadata.npz')
p=root/'log_tcells.npz'
files[str(p)]=sha(p)
x=sparse.load_npz(p).tocsr()
ci={c:i for i,c in enumerate(meta['cell_id'])}
gi={g:i for i,g in enumerate(meta['gene_id'])}
paired=here/'paired_results.json'
check=json.loads(paired.read_text())
arms=['high','low','weighted']
res=[]
for f in range(4):
    folder=root/'rarity_mechanism'/f'fold{f}'
    sp=read(folder/'split.npz')
    train=np.array([ci[i] for i in sp['training_cells']])
    test=np.array([ci[i] for i in sp['test_cells']])
    assert not set(meta['donor'][train])&set(meta['donor'][test])
    genes=np.array([gi[i] for i in sp['genes']])
    ix=np.r_[train,test]
    y=meta['celltype.l2'][ix]=='gdT'
    tr=np.arange(len(ix))<len(train)
    xx=x[ix][:,genes].astype(float)
    mu=np.asarray(xx[tr].mean(axis=0)).ravel()
    xt=xx[y]
    s2=np.asarray(xt.multiply(xt).sum(axis=1)).ravel()
    te=(~tr)[y]
    tid=meta['cell_id'][ix[y]]
    j,=np.where(meta['gene_symbol'][genes]=='TRDC')[0]
    obs=xt[:,j].toarray().ravel()
    for seed in range(3):
        a={c:read(folder/f'sample_{seed}_{c}.npz')['cell_id'] for c in arms}
        assert set(a['low'])==set(a['weighted'])
        small=np.isin(tid,a['low'])
        big=np.isin(tid,a['high'])
        assert np.all(~small|big) and not np.any(te&big) and small.sum()==50 and big.sum()==500
        groups=dict(kept=small,omitted=big&~small,unused=~big&~te,test=te)
        replay=next(r for r in check['rows'] if r['fold']==f and r['seed']==seed)
        for arch in (['relu','linear','pca'] if seed==0 else ['relu']):
            record=dict(fold=f,seed=seed,arch=arch,arms={},transitions=[])
            pred={}
            keep={}
            for c in arms:
                folder2=folder/f'{"linear" if arch=="pca" else arch}_{seed}_{c}'
                if arch=='pca':
                    o=read(folder2/'pca_reference.npz')
                    w=o['components'].astype(float)
                    fitmean=o['mean'].astype(float)
                    b=fitmean-w.T@(w@fitmean)
                else:
                    p=folder2/'selected.pt'
                    files[str(p)]=sha(p)
                    model=torch.load(p,weights_only=True,map_location='cpu')
                    w,b=model['W'].numpy().astype(float),model['b'].numpy().astype(float)
                    fitmean=np.asarray(x[[ci[i] for i in a[c]]][:,genes].astype(float).mean(axis=0)).ravel()
                q=np.linalg.qr(w.T)[0]
                def frac(mean):
                    return np.sum((xt@q-mean@q)**2,axis=1)/(s2-2*(xt@mean)+mean@mean)
                profile=frac(mu)
                fitprofile=frac(fitmean)
                assert np.all((profile>=0)&(profile<=1+1e-9))
                keep[c]=profile[te]
                pre=(xt@w.T)@w[:,j]+b[j]
                offset=float((w@mu)@w[:,j]+b[j])
                own=(obs-mu[j])*(w[:,j]@w[:,j])
                labels={}
                for key,m in groups.items():
                    pos=m&(obs>0)
                    labels[key]=dict(n=int(m.sum()),profile=float(profile[m].mean()),fitcenter=float(fitprofile[m].mean()),
                        measured=int(pos.sum()),off=int((pre[pos]<=0).sum()),pre=float(pre[pos].mean()),own=float(own[pos].mean()),
                        other=float((pre-offset-own)[pos].mean()),off_without_other=int(((offset+own)[pos]<=0).sum()))
                record['arms'][c]=dict(groups=labels,offset=offset,example=float(profile[te&(obs>0)][0]))
                if arch=='relu':
                    z=xt[te]@w.T
                    sc=read(folder2/'scale.npz')
                    z=(z[:,sc['variable']]-sc['mean'])/sc['scale']
                    for fam in ['logistic','MLP']:
                        if fam=='logistic':
                            mod=read(folder2/'model_gdT_logistic.npz')
                            scores=z@mod['coef'].ravel()+mod['intercept'].item()
                        else:
                            p=folder2/'model_gdT_MLP.pt'
                            files[str(p)]=sha(p)
                            mod=torch.load(p,map_location='cpu',weights_only=True)
                            h=np.maximum(0,z@mod['0.weight'].numpy().T+mod['0.bias'].numpy())
                            scores=h@mod['2.weight'].numpy().ravel()+mod['2.bias'].item()
                        prob=read(folder2/f'predictions_gdT_{fam}.npz')
                        np.testing.assert_array_equal(tid[te],prob['cell_id'][prob['y'].astype(bool)])
                        assert np.max(abs(expit(scores)-prob['p'].ravel()[prob['y'].astype(bool)]))<2e-6
                        pred[c,fam]=scores>=replay['details'][c][fam]['cut']
            if arch=='relu':
                for row in replay['groups']:
                    start,end,fam,tag=[row[k] for k in ('start','end','family','category')]
                    used=(pred[start,fam]==(tag in ['both','lost']))&(pred[end,fam]==(tag in ['both','gained']))
                    assert used.sum()==row['n'] and (obs[te][used]>0).sum()==row['measured']
                    old,new=keep[start][used],keep[end][used]
                    record['transitions'].append(dict(start=start,family=fam,category=tag,n=row['n'],
                        before=float(old.sum()),after=float(new.sum()),higher=int((new>old).sum())))
            res.append(record)
    print(f,'ok',flush=True)
assert len(res)==20
(here/'matched_results.json').write_text(json.dumps(dict(rows=res,source_sha256=files,paired_sha256=sha(paired),script_sha256=sha(Path(__file__))),indent=1,allow_nan=False)+'\n')
