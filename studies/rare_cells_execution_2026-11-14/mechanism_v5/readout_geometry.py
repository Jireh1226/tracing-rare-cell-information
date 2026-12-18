"""Matched contextual readouts and exact geometric accounting; no AE training."""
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
sys.path.insert(0,str(HERE.parent/'mechanism_v4'))
from common import guard,digest,save,now
from gate_audit import checkpoint_list,donor_weights
from allocation import basis
from decoder_controls import affine_fit
from followup import outcome,components


def factorize(W):
    W=np.asarray(W,dtype=float)
    _,s,v=np.linalg.svd(W,full_matrices=False)
    keep=s>max(W.shape)*np.finfo(float).eps*s[0]
    s=s[keep];v=v[keep];lam=np.square(s)
    leverage=np.square(v).sum(0)
    numerator=np.square((lam[:,None]*np.square(v)).sum(0))
    denominator=(np.square(lam[:,None])*np.square(v)).sum(0)
    D=np.divide(numerator,denominator,out=np.zeros(W.shape[1]),where=denominator>0)
    ratio=np.divide(D,leverage,out=np.zeros_like(D),where=leverage>0)
    norm2=np.square(W).sum(0);den=np.einsum('ij,ij->j',W,(W@W.T)@W)
    direct=np.divide(norm2**2,den,out=np.zeros_like(norm2),where=den>0)
    np.testing.assert_allclose(D,direct,atol=1e-12,rtol=1e-9)
    assert (ratio<=1+1e-10).all() and (ratio>=0).all()
    return dict(D=D,leverage=leverage,spectral_factor=ratio,singular_values=s)


def split_change(p0,r0,p1,r1):
    allocation=(r1+r0)/2*(p1-p0)
    spectral=(p1+p0)/2*(r1-r0)
    np.testing.assert_allclose(allocation+spectral,p1*r1-p0*r0,atol=1e-12)
    return allocation,spectral


def marker_excluded(z,xj,qj):
    return z-np.asarray(xj)[:,None]*np.asarray(qj)[None,:]


def entries(root):
    fits=checkpoint_list(root)
    result=[a|dict(encoder=a['model']) for a in fits]
    for f in range(3):
        for seed in range(5):
            ref=next(a for a in fits if a['fold']==f and a['seed']==seed and a['model']=='relu' and a['condition']=='low' and a['epoch']==400)
            result.append(dict(fold=f,seed=seed,encoder='untrained',condition='reference',epoch=0,
                checkpoint=str(Path(ref['checkpoint']).with_name('checkpoint_0000.npz'))))
            for c in ['zero','low','weighted','high']:
                path=(f'amendment_v2/zero_pca/f{f}_s{seed}.npz' if c=='zero' else
                      f'results/main_fits_v1/f{f}_s{seed}_d8_{c}_linear/pca_reference.npz')
                result.append(dict(fold=f,seed=seed,encoder='pca',condition=c,epoch=0,checkpoint=path))
    assert len(result)==255
    return result


def run(root):
    out=HERE/'readouts';out.mkdir(exist_ok=True)
    if (out/'START.json').exists():raise RuntimeError('Preserve prior attempt')
    (out/'parts').mkdir(exist_ok=True);(out/'geometry_arrays').mkdir(exist_ok=True)
    fits=entries(root)
    paths=[HERE/'READOUT_GEOMETRY_SPEC.md',Path(__file__),Path(affine_fit.__code__.co_filename),
           Path(outcome.__code__.co_filename),Path(components.__code__.co_filename),Path(donor_weights.__code__.co_filename),
           Path(basis.__code__.co_filename),Path(guard.__code__.co_filename),
           root/'data/raw/hca_observations.csv.gz']
    paths += [root/a['checkpoint'] for a in fits]
    paths += [root/p for p in ['results/main_fits_v1/SUMMARY.json','amendment_v2/zero/SUMMARY.json','amendment_v3/temporal/SUMMARY.json']]
    for f in range(3):
        folder=root/f'data/processed/fold_{f}'
        paths += [folder/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
        paths += [folder/f'samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),input_hashes=hashes,encoders=len(fits)))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy();records=[];geoms=[];audits=[]
    for f in range(3):
        folder=root/f'data/processed/fold_{f}';x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        part=np.load(folder/'partitions.npz');test=part['test'][labels[part['test']]=='cDC2']
        reserved=part['probe'][labels[part['probe']]=='cDC2'];assert len(reserved)==100
        assert not np.isin(reserved,np.r_[part['train'],part['validation'],part['test']]).any()
        meta=json.loads((folder/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        genes=pd.read_csv(folder/'genes.csv',index_col=0);yt=x[test][:,markers].toarray()
        for a in [a for a in fits if a['fold']==f]:
            seed=a['seed'];lo=np.load(folder/f'samples_seed_{seed}.npz')['low'];seen=lo[labels[lo]=='cDC2'];assert len(seen)==100
            sets={'seen':seen,'reserved':reserved};mean=donor_weights(donors[seen])@x[seen][:,markers].toarray()
            W=np.load(root/a['checkpoint'])['W'].astype(float);Q=basis(W);assert Q.shape==(8,2000)
            geom=factorize(W);ident={k:a[k] for k in ['fold','seed','encoder','condition','epoch']}
            name=f"f{f}_s{seed}_{a['encoder']}_{a['condition']}_e{a['epoch']}"
            np.savez_compressed(out/'geometry_arrays'/f'{name}.npz',**geom)
            for j,k in enumerate(markers):
                geoms.append(ident|dict(gene=str(genes.gene_symbols.iloc[k]),local_gene=int(k),
                    **{n:float(geom[n][k]) for n in ['D','leverage','spectral_factor']}))
            zt=np.asarray(x[test]@Q.T);start=len(records);checks=[]
            coef_save={}
            for readout_set,rr in sets.items():
                assert not set(donors[rr])&set(donors[test])
                z=np.asarray(x[rr]@Q.T);y=x[rr][:,markers].toarray();w=donor_weights(donors[rr])
                for j,k in enumerate(markers):
                    for mode in ['full','context']:
                        zz=z if mode=='full' else marker_excluded(z,y[:,j],Q[:,k])
                        tt=zt if mode=='full' else marker_excluded(zt,yt[:,j],Q[:,k])
                        coef,intercept,info=affine_fit(zz,y[:,j:j+1],w);pred=(tt@coef+intercept).ravel()
                        key=f'{readout_set}_{mode}_{j}'
                        coef_save[key+'_coef']=coef;coef_save[key+'_intercept']=intercept
                        checks.append(dict(readout_set=readout_set,mode=mode,gene=str(genes.gene_symbols.iloc[k]),**info))
                        for donor in meta['test_donors']:
                            use=donors[test]==donor
                            records.append(ident|dict(readout_set=readout_set,mode=mode,donor=donor,
                                gene=str(genes.gene_symbols.iloc[k]),fit_mean=float(w@y[:,j]))|
                                outcome(yt[use,j],pred[use],mean[j]))
            np.savez_compressed(out/'parts'/f'{name}_coefficients.npz',basis=Q,seen_rows=seen,reserved_rows=reserved,**coef_save)
            pd.DataFrame(records[start:]).to_csv(out/'parts'/f'{name}.csv',index=False)
            save(out/'parts'/f'{name}_audit.json',dict(identity=ident,fits=checks,reference_mean=mean,
                seen_rows=seen,reserved_rows=reserved))
            audits.append(ident);print(json.dumps(ident|dict(status='complete')),flush=True)
    pd.DataFrame(records).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(geoms).to_csv(out/'marker_geometry.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),encoders=len(audits),score_rows=len(records),
        geometry_rows=len(geoms),input_hashes=hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
