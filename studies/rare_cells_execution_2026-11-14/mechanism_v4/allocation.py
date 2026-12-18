"""Invariant subspace comparison with existing condition-matched PCA."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import digest,guard,save,now,geometry
from gate_audit import checkpoint_list,donor_weights
from summarize_gates import interval


def basis(W):
    _,s,v=np.linalg.svd(W,full_matrices=False)
    tol=max(W.shape)*np.finfo(float).eps*s[0] if len(s) else 0.
    return v[s>tol]


def comparison(W,P,q):
    v,w=basis(W),basis(P)
    cosine=np.linalg.svd(v@w.T,compute_uv=False)
    distance=float(np.sqrt(max(0,len(v)+len(w)-2*np.square(cosine).sum())))
    norm=float(q@q)
    return dict(rank=len(v),pca_rank=len(w),projector_distance=distance,
        cosine_min=float(cosine.min()) if len(cosine) else None,
        cosine_mean=float(cosine.mean()) if len(cosine) else None,
        capture=float(np.square(v@q).sum()/norm) if norm else None,
        pca_capture=float(np.square(w@q).sum()/norm) if norm else None), np.square(v).sum(0),np.square(w).sum(0)


def run(root):
    out=root/'mechanism_v4/allocation'
    out.mkdir(exist_ok=True)
    if (out/'START.json').exists():raise RuntimeError('Preserve existing allocation audit')
    fits=checkpoint_list(root)
    paths=[HERE/'ALLOCATION_SPEC.md',Path(__file__),root/'data/raw/hca_observations.csv.gz',
           Path(geometry.__code__.co_filename),Path(donor_weights.__code__.co_filename),HERE/'gate_audit.py']
    paths += [root/n for n in ['results/main_fits_v1/SUMMARY.json',
              'amendment_v2/zero/SUMMARY.json','amendment_v3/temporal/SUMMARY.json',
              'amendment_v2/zero_pca/SUMMARY.json']]
    for f in range(3):
        data=root/f'data/processed/fold_{f}'
        paths += [data/n for n in ['expression_log1p.npz','partitions.npz','genes.csv','manifest.json']]
    pca_files={}
    producer_paths={}
    for a in fits:
        key=(a['fold'],a['seed'],a['condition'])
        if a['condition']=='zero':
            p=root/f"amendment_v2/zero_pca/f{a['fold']}_s{a['seed']}.npz"
            receipt=root/'amendment_v2/zero_pca/SUMMARY.json'
            sample=root/f"amendment_v2/zero/f{a['fold']}_s{a['seed']}_samples.npz"
        else:
            p=root/f"results/main_fits_v1/f{a['fold']}_s{a['seed']}_d8_{a['condition']}_linear/pca_reference.npz"
            receipt=p.parent/'pca_check.json'
            sample=root/f"data/processed/fold_{a['fold']}/samples_seed_{a['seed']}.npz"
            paths += [p.parent/'config.json',p.parent/'result.json']
        pca_files[key]=p
        producer_paths[key]=(receipt,sample)
        paths += [root/a['checkpoint'],receipt,sample]
    paths+=list(pca_files.values())
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    records=[];markers_rows=[];contrast_rows=[]
    for f in range(3):
        data=root/f'data/processed/fold_{f}'
        x=sparse.load_npz(data/'expression_log1p.npz').astype(float)
        parts=np.load(data/'partitions.npz');reserved=parts['probe']
        for split in ['train','validation','test']:
            assert not np.isin(reserved,parts[split]).any()
        meta=json.loads((data/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        genes=pd.read_csv(data/'genes.csv',index_col=0)
        means=[]
        for population in ['cDC2','Pre-cDC']:
            rr=reserved[labels[reserved]==population]
            assert len(rr)==100 and not np.isin(rr,parts['test']).any()
            means.append(donor_weights(donors[rr])@x[rr].toarray())
        q=means[0]-means[1]
        without=q.copy();without[markers]=0
        contrast_rows.append(dict(fold=f,norm_squared=float(q@q),without_markers_norm_squared=float(without@without)))
        for a in [t for t in fits if t['fold']==f]:
            cp=np.load(root/a['checkpoint']);W=cp['W'].astype(float)
            pc=np.load(pca_files[(f,a['seed'],a['condition'])]);P=pc['W'].astype(float)
            receipt,sample=producer_paths[(f,a['seed'],a['condition'])]
            provenance=json.loads(receipt.read_text())
            if a['condition']=='zero':
                record=next(r for r in provenance['records'] if r['fold']==f and r['seed']==a['seed'])
                assert record['sample_sha256']==digest(sample)
                assert record['pca_sha256']==digest(pca_files[(f,a['seed'],a['condition'])])
            else:
                np.testing.assert_allclose(pc['eigenvalues'],provenance['eigenvalues_including_next'],atol=1e-12)
                folder=pca_files[(f,a['seed'],a['condition'])].parent
                config=json.loads((folder/'config.json').read_text())
                result=json.loads((folder/'result.json').read_text())
                assert result['config_sha256']==digest(folder/'config.json')
                assert config['metadata']['sample_sha256']==digest(sample)
                assert config['metadata']['condition']==a['condition'] and config['metadata']['fold']==f
            rr=np.load(sample)[a['condition']]
            weights=np.ones(len(rr),dtype=float)
            if a['condition']=='weighted':
                target=labels[rr]=='cDC2'
                weights=np.load(sample)['weights'].astype(float)
                np.testing.assert_allclose(weights[target].sum()/weights.sum(),.05,atol=1e-8)
            mean=np.asarray(x[rr].T@weights).ravel()/weights.sum()
            np.testing.assert_allclose(P@P.T,np.eye(8),atol=1e-10)
            np.testing.assert_allclose(pc['b'],mean-(mean@P.T)@P,atol=1e-9)
            res,lev,pcalev=comparison(W,P,q)
            res2,_,_=comparison(W,P,without)
            ident={k:a[k] for k in ['fold','seed','condition','model','epoch']}
            eig=pc['eigenvalues']
            assert len(eig)>=9
            records.append(ident|res|dict(capture_without_markers=res2['capture'],
                pca_capture_without_markers=res2['pca_capture'],eigengap=float(eig[7]-eig[8]),
                relative_eigengap=float((eig[7]-eig[8])/eig[7]) if eig[7]>0 else None))
            g=geometry(W,markers)
            for j,k in enumerate(markers):
                markers_rows.append(ident|dict(gene=str(genes.gene_symbols.iloc[k]),
                    gene_id=str(genes.index[k]),D=float(g['D'][j]),leverage=float(lev[k]),
                    pca_leverage=float(pcalev[k])))
    pd.DataFrame(records).to_csv(out/'subspaces.csv',index=False)
    pd.DataFrame(markers_rows).to_csv(out/'markers.csv',index=False)
    pd.DataFrame(contrast_rows).to_csv(out/'contrast_definitions.csv',index=False)
    levels=pd.DataFrame(records)
    basekeys=['seed','condition','model','epoch']
    metrics=['projector_distance','capture','pca_capture','capture_without_markers',
             'pca_capture_without_markers','relative_eigengap']
    seedlevels=levels.groupby(basekeys,as_index=False)[metrics].mean()
    seedlevels.to_csv(out/'seed_subspaces.csv',index=False)
    gm=pd.DataFrame(markers_rows)
    panel=gm.groupby(basekeys+['fold'],as_index=False)[['D','leverage','pca_leverage']].mean()
    panel['gene']='PANEL'
    gm=pd.concat([gm,panel],ignore_index=True).groupby(basekeys+['gene'],as_index=False)[['D','leverage','pca_leverage']].mean()
    gm.to_csv(out/'seed_marker_allocation.csv',index=False)
    contrasts=[]
    for source,metricnames in [(seedlevels,metrics),(gm,['D','leverage','pca_leverage'])]:
        keys=['model','epoch']+(['gene'] if 'gene' in source else [])
        for key,g in source.groupby(keys):
            ident=dict(zip(keys,key))
            for metric in metricnames:
                pivot=g.pivot(index='seed',columns='condition',values=metric).reindex(range(5))
                for first,second in [('weighted','low'),('low','high'),('low','zero')]:
                    contrasts.append(ident|dict(metric=metric,contrast=first+' minus '+second)|
                                     interval(pivot[first]-pivot[second]))
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),checkpoints=len(records),input_hashes=hashes))
    print(pd.DataFrame(records).groupby(['model','epoch','condition'])[
        ['projector_distance','capture','pca_capture','capture_without_markers','pca_capture_without_markers']].mean().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):run(guard(a.root))
