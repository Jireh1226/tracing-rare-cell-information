"""Post-hoc geometric comparison, anchored to the same training-only contrast in the original genes.
CD8 TEM is the most common non-target neighbor in previously inspected aggregate results.
No classifier or threshold defines the direction. Predictions stratify a secondary check only.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='2'
from pathlib import Path
import hashlib,json,collections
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
thresholds=json.loads((out/'detection_results.json').read_text())
files['detection_results.json']=sha(out/'detection_results.json')
rows=[]
arms=['high','low','weighted']
def count(a):return dict(collections.Counter(a.tolist()))
def summarize(a):
    return dict(mean=float(a.mean()),quantiles=np.quantile(a,[.1,.25,.5,.75,.9]).tolist())
def compare(h,l):
    return dict(down=int(sum(l<h-1e-12)),up=int(sum(l>h+1e-12)),mean_change=float(np.mean(l-h)))
for fold in range(4):
    folder=root/'rarity_mechanism'/f'fold{fold}'
    cf=root/'cell_tracking'/f'fold{fold}'
    split=load(folder/'split.npz')
    ids=load(cf/'identities.npz')
    np.testing.assert_array_equal(ids['gene_id'],split['genes'])
    genes=np.array([gi[i] for i in split['genes']])
    test=np.array([ci[i] for i in split['test_cells']])
    train=np.array([ci[i] for i in split['training_cells']])
    assert not set(donors[test])&set(donors[train])
    xt=x[train][:,genes].astype(float)
    y=labels[train]
    ref=[np.asarray(xt[y==v].mean(axis=0)).ravel() for v in ('gdT','CD8 TEM')]
    delta=ref[0]-ref[1]
    panel=ids['gdT_markers']
    ctrl=ids['gdT_matched']
    assert set(meta['gene_symbol'][genes][panel])=={'TRGV9','TRDV2','TRDC'}
    q=ids['query_label']=='gdT'
    ti=test[np.isin(labels[test],['gdT','CD8 TEM'])]
    target=labels[ti]=='gdT'
    np.testing.assert_array_equal(meta['cell_id'][ti][target],ids['query_id'][q])
    xx=x[ti][:,genes].astype(float)
    mark_delta=np.zeros_like(delta)
    mark_delta[panel]=delta[panel]
    nonmark=delta-mark_delta
    xm=xx[:,panel].toarray()-ref[1][panel]
    def along(d):
        return (xx@d-ref[1]@d)
    raw=along(delta)/(delta@delta)
    rawpanel=along(mark_delta)/(mark_delta@mark_delta)
    group=[]
    for seed in range(3):
        cut=next(i for i in thresholds['rows'] if i['seed']==seed and i['fold']==fold)
        models={}
        for c in arms:
            sub=f'relu_{seed}_{c}'
            unit=folder/sub
            p=unit/'selected.pt'
            files[str(p)]=sha(p)
            w=torch.load(p,weights_only=True,map_location='cpu')['W'].numpy().astype(float)
            # P = W' (W W')^{-1} W. Evaluate by a solve and check independently by QR.
            gram=w@w.T
            def project(d):return w.T@np.linalg.solve(gram,w@d)
            u=np.linalg.qr(w.T)[0]
            projected=project(delta)
            np.testing.assert_allclose(projected,u@(u.T@delta),rtol=1e-8,atol=1e-10)
            np.testing.assert_allclose(project(projected),projected,atol=1e-10)
            basis=u[panel]
            isolated=xm@basis
            prop=np.sum(isolated**2,axis=1)/np.sum(xm**2,axis=1)
            assert np.isfinite(prop).all() and prop.max()<=1.000001
            def retained(d):return float(np.sum((u.T@d)**2)/(d@d))
            geo=dict(full=retained(delta),panel=retained(mark_delta),remainder=retained(nonmark),
                     norms=np.linalg.norm(w[:,panel],axis=0).tolist(),marker_leverage=np.sum(basis**2,axis=1).tolist(),
                     control_leverage=np.sum(u[ctrl]**2,axis=1).tolist(),
                     panel_fraction=float((mark_delta@mark_delta)/(delta@delta)))
            loc=along(projected)/(delta@delta)
            pm=project(mark_delta)/(mark_delta@mark_delta)
            pmown=xm@pm[panel]
            ploc=along(pm)
            # The marker contribution below is relative to the common CD8 TEM reference.
            own=xm@projected[panel]/(delta@delta)
            rem=loc-own
            score=load(unit/'predictions_gdT_logistic.npz')
            m=load(unit/'model_gdT_logistic.npz')
            sc=load(unit/'scale.npz')
            v=np.zeros(50)
            v[sc['variable']]=m['coef'].ravel()/sc['scale']
            b=m['intercept'].item()-v[sc['variable']]@sc['mean']
            threshold=cut['details'][c+'_intact']
            detected=(xx[target]@(w.T@v)+b)>=threshold['cut_logit']
            assert sum(detected)==threshold['detected']
            orig=load(cf/sub/'cell_metrics_original.npz')
            nn=load(cf/sub/'neighbors_original.npz')['indices'][q,:15]
            typ=ids['reference_label'][nn]
            models[c]=dict(geo=geo,location=loc,own=own,remainder=rem,panel_location=ploc,
                     panel_own=pmown,panel_other=ploc-pmown,marker_fraction=prop,detected=detected,nn=nn,
                     neighbor_type=typ,margin=orig['centroid_margin'][q],competitor=orig['nearest_other_type'][q])
        group.append(models)
        print(fold,seed,flush=True)
    def avg(c,k):return np.mean([m[c][k] for m in group],axis=0)
    for donor in np.unique(donors[ti]):
        a=(donors[ti]==donor)&target
        b=(donors[ti]==donor)&~target
        use=donors[ti][target]==donor
        record=dict(fold=fold,donor=str(donor),n=int(a.sum()),n_cd8=int(b.sum()),arms={},changes={},misses=[])
        for c in ['raw',*arms]:
            if c=='raw':
                vals=dict(location=raw,panel_location=rawpanel)
            else:
                vals={k:avg(c,k) for k in ('location','own','remainder','panel_location','panel_own','panel_other','marker_fraction')}
            r={k:dict(gdt=summarize(v[a]),cd8=summarize(v[b]),gap=float(v[a].mean()-v[b].mean())) for k,v in vals.items()}
            if c!='raw':
                r['geo']={k:np.mean([m[c]['geo'][k] for m in group],axis=0).tolist() for k in group[0][c]['geo']}
                r['neighbors']=count(np.concatenate([m[c]['neighbor_type'][use].ravel() for m in group]))
            record['arms'][c]=r
        for h,l in [('raw','high'),('high','low'),('low','weighted')]:
            comparison={}
            for k in (['location','panel_location'] if h=='raw' else vals):
                x1=(raw if k=='location' else rawpanel) if h=='raw' else avg(h,k)
                comparison[k]=compare(x1[a],avg(l,k)[a])
            if h!='raw':
                u0=avg(h,'margin')[use]
                u1=avg(l,'margin')[use]
                crossed=(u0>0)&(u1<=0)
                closest=np.stack([m[l]['competitor'][use] for m in group])
                comparison['crossed']=int(crossed.sum())
                comparison['crossed_closest_votes']=count(closest[:,crossed].ravel())
            record['changes'][h+'_'+l]=comparison
        for seed,m in enumerate(group):
            lost=use&m['high']['detected']&~m['low']['detected']
            kept=use&m['high']['detected']&m['low']['detected']
            for key,mask in [('lost',lost),('kept',kept)]:
                if not mask.any(): continue
                r=dict(seed=seed,key=key,count=int(mask.sum()),conditions={})
                for c in arms:
                    v=m[c]
                    r['conditions'][c]=dict(neighbors=count(v['neighbor_type'][mask].ravel()),
                        nearest=count(v['competitor'][mask]),positive=int(sum(v['margin'][mask]>0)),
                        **{k:float(v[k][target][mask].mean()) for k in vals})
                for h,l in [('high','low'),('low','weighted')]:
                    old,new=m[h],m[l]
                    r[h+'_'+l]=dict(shared=int(sum((old['nn'][mask,:,None]==new['nn'][mask,None,:]).any(axis=2).sum(axis=1))),
                          changed_type=int(sum(old['competitor'][mask]!=new['competitor'][mask])),
                          own_out=int(sum((old['margin'][mask]>0)&(new['margin'][mask]<=0))),
                          position_lower=int(sum(old['location'][target][mask]>new['location'][target][mask])),
                          marker_lower=int(sum(old['marker_fraction'][target][mask]>new['marker_fraction'][target][mask])))
                record['misses'].append(r)
        rows.append(record)
assert sum(a['n'] for a in rows)==3649
(out/'positions_results.json').write_text(json.dumps(dict(rows=rows,source_sha256=files,script_sha256=sha(Path(__file__))),indent=1)+'\n')
