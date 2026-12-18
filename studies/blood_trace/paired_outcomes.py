"""Pair positions, neighborhoods, decoder gates and two classifier outcomes by test identifier."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import hashlib,json,collections
import numpy as np
from scipy import sparse
from scipy.special import expit
from scipy.stats import spearmanr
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
ranks=[]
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
    train=np.array([ci[i] for i in split['training_cells']])
    assert not set(meta['donor'][test]) & set(meta['donor'][train])
    xt=x[train][:,genes].astype(float)
    yt=meta['celltype.l2'][train]
    panel=ids['gdT_markers']
    j=panel[-1]
    assert meta['gene_symbol'][genes[j]]=='TRDC'
    mu=np.asarray(xt[yt=='CD8 TEM'].mean(axis=0)).ravel()
    delta=np.asarray(xt[yt=='gdT'].mean(axis=0)).ravel()-mu
    xm=xx[:n][y][:,panel].toarray()
    dif=xm-mu[panel]
    measured=xm[:,-1]>0
    tq=ids['query_label']=='gdT'
    np.testing.assert_array_equal(ids['query_id'][tq],split['test_cells'][y])
    families=['logistic','MLP']
    arms=['high','low','weighted']
    rankeds=[]
    for seed in range(3):
        arms_data={}
        details={}
        for arm in arms:
            name=f'relu_{seed}_{arm}'
            unit=folder/name
            sc=load(unit/'scale.npz')
            p=unit/'selected.pt'
            files[str(p)]=sha(p)
            fit=torch.load(p,weights_only=True,map_location='cpu')
            w=fit['W'].numpy().astype(float)
            z=xx@w.T
            basis=np.linalg.qr(w.T)[0]
            coef=basis@(basis.T@delta)/(delta@delta)
            position=xx[:n][y]@coef-mu@coef
            marker_signal=dif@coef[panel]
            energy=np.sum((dif@basis[panel])**2,axis=1)/np.sum(dif*dif,axis=1)
            gate=z[:n][y]@w[:,j]+float(fit['b'][j])
            path=root/'cell_tracking'/f'fold{f}'/name
            near=load(path/'neighbors_original.npz')['indices'][tq,:15]
            a=arms_data[arm]=dict(pos=position,marker=marker_signal,energy=energy,pre=gate,neighbors=near)
            t={}
            for fam in families:
                pred=load(unit/f'predictions_gdT_{fam}.npz')
                np.testing.assert_array_equal(split['test_cells'],pred['cell_id'])
                np.testing.assert_array_equal(y,pred['y'])
                if fam=='MLP':
                    p=unit/'model_gdT_MLP.pt'
                    files[str(p)]=sha(p)
                    nn=torch.load(p,map_location='cpu',weights_only=True)
                    scaled=(z[:,sc['variable']]-sc['mean'])/sc['scale']
                    h=np.maximum(0,scaled@nn['0.weight'].numpy().T+nn['0.bias'].numpy())
                    scores=h@nn['2.weight'].numpy().ravel()+nn['2.bias'].item()
                else:
                    model=load(unit/'model_gdT_logistic.npz')
                    v=model['coef'].ravel()/sc['scale']
                    scores=z[:,sc['variable']]@v+model['intercept'].item()-sc['mean']@v
                err=float(np.max(abs(expit(scores[:n])-pred['p'].ravel())))
                assert err<1e-4,err
                cut,fp,neg=classify(scores[n:],vy)
                det=scores[:n]>=cut
                a[fam]=det[y]
                rnk=np.zeros(int(sum(y)))
                ap=[]
                for donor in np.unique(d):
                    use=d==donor
                    reference=np.sort(pred['p'].ravel()[use&~y])
                    value=pred['p'].ravel()[use&y]
                    rnk[d[y]==donor]=(np.searchsorted(reference,value,'left')+np.searchsorted(reference,value,'right'))/(2*len(reference))
                    ap.append(float(average_precision_score(y[use],pred['p'].ravel()[use])))
                a[fam+'_rank']=rnk
                t[fam]=dict(validation_fp=fp,validation_neg=neg,cut=cut,test_fp=int(sum(det&~y)),test_neg=int(sum(~y)),
                    detected=int(sum(det&y)),ap=ap,max_error=err)
            details[arm]=t
            print(f,seed,arm,flush=True)
        rankeds.append({k:{v:m[v] for v in ['pos','marker','energy','logistic_rank','MLP_rank']} for k,m in arms_data.items()})
        output=[]
        for start,end in [('high','low'),('low','weighted')]:
            old,new=arms_data[start],arms_data[end]
            same=(old['neighbors'][:,:,None]==new['neighbors'][:,None,:]).any(axis=2).sum(axis=1)
            for fam in families:
                for tag,x0,x1 in [('both',True,True),('gained',False,True),('lost',True,False),('neither',False,False)]:
                    mask=(old[fam]==x0)&(new[fam]==x1)
                    other='MLP' if fam=='logistic' else 'logistic'
                    rec=dict(start=start,end=end,family=fam,category=tag,n=int(sum(mask)),shared=int(sum(same[mask])),
                        measured=int(sum(measured&mask)),gained_both=int(sum(mask&~old[other]&new[other])),
                        recovered=int(sum(mask&arms_data['high'][fam])),higher=int(sum(mask&(new['pos']>old['pos']))),
                        larger_marker=int(sum(mask&(new['marker']>old['marker']))),
                        larger_energy=int(sum(mask&(new['energy']>old['energy']))))
                    for key,arm in [('before',old),('after',new)]:
                        rec[key]=dict(pos=float(sum(arm['pos'][mask])),marker=float(sum(arm['marker'][mask])),
                            energy=float(sum(arm['energy'][mask])),rank=float(sum(arm[fam+'_rank'][mask])),
                            zero_measured=int(sum(measured&mask&(arm['pre']<=0))))
                    output.append(rec)
        rows.append(dict(fold=f,seed=seed,details=details,groups=output))
    def armavg(k,arm):return np.mean([r[arm][k] for r in rankeds],axis=0)
    for donor in np.unique(d):
        use=d[y]==donor
        for fam in families:
            for start,end in [('high','low'),('low','weighted')]:
                dr=armavg(fam+'_rank',end)-armavg(fam+'_rank',start)
                dp=armavg('pos',end)-armavg('pos',start)
                dm=armavg('marker',end)-armavg('marker',start)
                ranks.append(dict(donor=str(donor),fold=f,start=start,family=fam,n=int(sum(use)),
                    rank_up=int(sum(use&(dr>1e-12))),rank_down=int(sum(use&(dr< -1e-12))),
                    up_both=int(sum(use&(dr>1e-12)&(dp>0))),down_both=int(sum(use&(dr< -1e-12)&(dp<0))),
                    rho_position=float(spearmanr(dr[use],dp[use]).statistic),
                    rho_marker=float(spearmanr(dr[use],dm[use]).statistic)))
assert len(rows)==12 and len(ranks)==32
(out/'paired_results.json').write_text(json.dumps(dict(rows=rows,ranks=ranks,source_sha256=files,script_sha256=sha(Path(__file__))),allow_nan=False,indent=1)+'\n')
