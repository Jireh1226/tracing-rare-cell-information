"""Fixed-endpoint duration analysis; no checkpoint or marker selection."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import guard,digest,geometry,save,now
from assays import donor_weights,decomposition,original,affine_fit


def ci(v):
    v=np.asarray(v);assert len(v)==5 and np.isfinite(v).all()
    h=t.ppf(.975,4)*v.std(ddof=1)/np.sqrt(5)
    return dict(mean=float(v.mean()),low=float(v.mean()-h),high=float(v.mean()+h),seeds=v.tolist())


def rowspace(W):
    _,s,vh=np.linalg.svd(W,full_matrices=False)
    tol=max(W.shape)*np.finfo(float).eps*s[0] if len(s) else 0.
    return vh[s>tol],s


def projector_distance(A,B):
    va,sa=rowspace(A);vb,sb=rowspace(B)
    squared=len(va)+len(vb)-2*np.square(va@vb.T).sum()
    return float(np.sqrt(max(0.,squared))),len(va),len(vb),sa,sb


def analyze(root):
    folder=HERE/'temporal';meta=json.loads((folder/'SUMMARY.json').read_text())
    assert meta['status']=='complete' and len(meta['fits'])==60 and not meta['failures']
    out=folder/'analysis_v2';out.mkdir(exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Preserve completed temporal analysis')
    (out/'coefficients').mkdir(exist_ok=True)
    input_paths=[root/'data/raw/hca_observations.csv.gz',HERE/'summary/conditional_seed_means.csv',
        root/'amendment_v2/analysis_original/geometry.csv',root/'amendment_v2/analysis_zero/geometry.csv']
    for f in range(3):
        data=root/f'data/processed/fold_{f}'
        input_paths += [data/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
        input_paths += [data/f'samples_seed_{s}.npz' for s in range(5)]
    input_hashes={str(p.relative_to(root)):digest(p) for p in input_paths}
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    scores=[];geoms=[];drifts=[];checks=[]
    for f in range(3):
        data=root/f'data/processed/fold_{f}';x=sparse.load_npz(data/'expression_log1p.npz').astype(float)
        parts=np.load(data/'partitions.npz');manifest=json.loads((data/'manifest.json').read_text())
        markers=np.array(manifest['panel_local']['cDC2']);genes=pd.read_csv(data/'genes.csv',index_col=0)
        test=parts['test'][labels[parts['test']]=='cDC2'];yt=x[test][:,markers].toarray()
        for fit in [a for a in meta['fits'] if a['fold']==f]:
            dest=root/fit['run'];s,c=fit['seed'],fit['condition']
            prefix=json.loads((dest/'PREFIX_VERIFIED.json').read_text());assert prefix['exact']
            sample=np.load(data/f'samples_seed_{s}.npz');rr=sample['low'][labels[sample['low']]=='cDC2']
            w=donor_weights(donors[rr]);y=x[rr][:,markers].toarray();mean=w@y
            reference=np.load(dest/'checkpoint_0400.npz')['W'].astype(float)
            old_norm=np.linalg.norm(reference,axis=0);normalized_ref=np.divide(reference,old_norm,
                out=np.zeros_like(reference),where=old_norm>0)
            gram_ref=normalized_ref.T@normalized_ref
            for epoch in [800,1200,1600]:
                cp=dest/f'checkpoint_{epoch:04d}.npz';a=np.load(cp);W,b=a['W'].astype(float),a['b'].astype(float)
                ident=dict(fold=f,seed=s,condition=c,width=8,model='relu',epoch=epoch)
                geo=geometry(W,markers)
                for j,k in enumerate(markers):
                    geoms.append(ident|dict(gene=str(genes.gene_symbols.iloc[k]),D=geo['D'][j],
                        norm=geo['norm'][j],leverage=geo['leverage'][j],restricted_D=geo['restricted_D'][j]))
                norm=np.linalg.norm(W,axis=0);wn=np.divide(W,norm,out=np.zeros_like(W),where=norm>0)
                distance,rank,reference_rank,singular,reference_singular=projector_distance(W,reference)
                drifts.append(ident|dict(normalized_gram_rms=float(np.sqrt(np.square(wn.T@wn-gram_ref).mean())),
                    row_projector_frobenius=distance,rank=rank,reference_rank=reference_rank,
                    singular_values=json.dumps(singular.tolist()),reference_singular_values=json.dumps(reference_singular.tolist()),
                    weight_norm_squared=float(np.square(W).sum())))
                if epoch==1200:continue
                z=x[rr]@W.T;zt=x[test]@W.T
                coef,bias,diag=affine_fit(z,y,w);po=original(z,W,b,markers,'relu');pot=original(zt,W,b,markers,'relu')
                sc=[];sb=[]
                for j in range(len(markers)):
                    q,r,_=affine_fit(po[:,j:j+1],y[:,j:j+1],w);sc.append(q[0,0]);sb.append(r[0])
                preds=dict(original=pot,conditional_affine=zt@coef+bias,
                    scalar_calibrated=pot*np.array(sc)+np.array(sb),
                    conditional_clipped=np.maximum(zt@coef+bias,0),mean=np.broadcast_to(mean,yt.shape))
                for donor in manifest['test_donors']:
                    mask=donors[test]==donor
                    for j,k in enumerate(markers):
                        for subset in ['all_target','observed_positive']:
                            use=mask & ((yt[:,j]>0) if subset=='observed_positive' else True)
                            if use.sum()<5:continue
                            truth=yt[use,j:j+1];base=float(np.square(truth-mean[j]).mean())
                            for decoder,p in preds.items():
                                mse,bb,vp,vy,cov=decomposition(truth,p[use,j:j+1])
                                scores.append(ident|dict(donor=donor,gene=str(genes.gene_symbols.iloc[k]),
                                    decoder=decoder,subset=subset,mse=float(mse[0]),mean_mse=base,
                                    skill=1-float(mse[0])/base,variation_skill=float((2*cov[0]-vp[0])/base),variation_gain=float(2*cov[0]-vp[0]),
                                    bias_gain=float(base-vy[0]-bb[0]),
                                    bias_squared=float(bb[0]),prediction_variance=float(vp[0]),
                                    truth_variance=float(vy[0]),covariance=float(cov[0])))
                cf=out/'coefficients'/f'f{f}_s{s}_{c}_e{epoch}.npz'
                np.savez_compressed(cf,coef=coef,intercept=bias,scalar_coef=sc,scalar_bias=sb,
                    mean=mean,markers=markers,rows=rr,weights=w)
                checks.append(ident|diag|dict(checkpoint_sha256=digest(cp),coefficient_sha256=digest(cf)))
    pd.DataFrame(scores).to_csv(out/'conditional.csv',index=False)
    pd.DataFrame(geoms).to_csv(out/'geometry.csv',index=False)
    pd.DataFrame(drifts).to_csv(out/'invariant_drift.csv',index=False)
    save(out/'fit_audit.json',checks)
    assert all(digest(root/p)==h for p,h in input_hashes.items())
    save(out/'INPUT_MANIFEST.json',dict(utc=now(),input_hashes=input_hashes,
        dependencies={str(Path(fn.__code__.co_filename).relative_to(root)):digest(fn.__code__.co_filename)
            for fn in [geometry,affine_fit,donor_weights,decomposition,original]}))
    summarize(root)


def summarize(root):
    out=HERE/'temporal/analysis_v2'
    current=pd.read_csv(out/'conditional.csv');metrics=['mse','skill','variation_skill','variation_gain','bias_gain']
    keys=['seed','epoch','model','condition','decoder','subset']
    panel=current.groupby(keys+['donor'],as_index=False)[metrics].mean();panel['gene']='PANEL'
    both=pd.concat([current[keys+['donor','gene']+metrics],panel[keys+['donor','gene']+metrics]])
    new=both.groupby(keys+['gene'],as_index=False)[metrics].mean()
    old=pd.read_csv(HERE/'summary/conditional_seed_means.csv')
    old=old[(old.model=='relu')&(old.epoch==400)][keys+['gene']+metrics]
    score=pd.concat([old,new],ignore_index=True);score.to_csv(out/'seed_scores.csv',index=False)
    geometry_rows=[]
    for source in ['original','zero']:
        a=pd.read_csv(root/f'amendment_v2/analysis_{source}/geometry.csv')
        geometry_rows.append(a[(a.width==8)&(a.model=='relu')&(a.checkpoint.astype(str)=='400')])
    geometry_rows.append(pd.read_csv(out/'geometry.csv'))
    geom=pd.concat(geometry_rows,ignore_index=True)
    # Original geometry convention: equal marker/fold averages, not donor-weighted.
    panel=geom.groupby(['seed','epoch','condition'],as_index=False).D.mean();panel['gene']='PANEL'
    single=geom.groupby(['seed','epoch','condition','gene'],as_index=False).D.mean()
    gs=pd.concat([panel,single]);gs.to_csv(out/'geometry_seed_means.csv',index=False)
    contrasts=[];changes=[];persistence=[]
    for identity,rows in score.groupby(['decoder','subset','gene']):
        ident=dict(zip(['decoder','subset','gene'],identity))
        for metric in metrics:
            p=rows.pivot(index='seed',columns=['condition','epoch'],values=metric)
            for a,b in [('low','zero'),('weighted','low'),('low','high')]:
                delta={e:p[a,e]-p[b,e] for e in [400,800,1600]}
                for e,v in delta.items():contrasts.append(ident|dict(metric=metric,contrast=a+' minus '+b,epoch=e)|ci(v))
                for e in [400,800]:changes.append(ident|dict(metric=metric,contrast=a+' minus '+b,from_epoch=e,to_epoch=1600)|ci(delta[1600]-delta[e]))
                if metric=='variation_skill' and a+' minus '+b in ['low minus zero','weighted minus low']:
                    persistence.append(ident|dict(contrast=a+' minus '+b,reference_mean=float(delta[400].mean()),
                        positive_reference_eligible=bool(delta[400].mean()>0),
                        estimand='G1600 - 0.75 G400')|ci(delta[1600]-.75*delta[400]))
    gc=[];gt=[]
    for gene,rows in gs.groupby('gene'):
        p=rows.pivot(index='seed',columns=['condition','epoch'],values='D')
        for a,b in [('low','high'),('weighted','low')]:
            delta={e:p[a,e]-p[b,e] for e in [400,800,1600]}
            for e,v in delta.items():gc.append(dict(gene=gene,contrast=a+' minus '+b,epoch=e)|ci(v))
            for e in [400,800]:gt.append(dict(gene=gene,contrast=a+' minus '+b,from_epoch=e,to_epoch=1600)|ci(delta[1600]-delta[e]))
    save(out/'SUMMARY.json',dict(utc=now(),status='complete',conditional_contrasts=contrasts,
        conditional_changes=changes,persistence=persistence,geometry_contrasts=gc,geometry_changes=gt,
        geometry_tolerance=.0004863640149652737,spec_sha256=digest(HERE/'TEMPORAL_SPEC.md'),
        script_sha256=digest(__file__),scope='Exploratory fixed-horizon analysis, not equilibrium or replacement primary.'))
    print('Duration analysis complete; scientific review still required.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):analyze(guard(a.root))
