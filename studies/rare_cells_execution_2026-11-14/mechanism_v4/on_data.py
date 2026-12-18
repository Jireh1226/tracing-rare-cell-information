"""Train-only bidirectional code maps and fixed canonical variates."""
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
from common import guard,digest,save,now
from decoder_controls import affine_fit
from allocation import basis
from gate_audit import checkpoint_list


def cca(a,b):
    am,bm=a.mean(0),b.mean(0);ac=a-am;bc=b-bm
    def white(z):
        u,s,v=np.linalg.svd(z,full_matrices=False)
        eig=np.square(s)/len(z);keep=eig>max(0,eig[0])*1e-10
        return v[keep].T/s[keep]*np.sqrt(len(z)),np.sort(eig),u[:,keep]
    aw,ae,au=white(ac);bw,be,bu=white(bc)
    u,s,vt=np.linalg.svd(au.T@bu,full_matrices=False)
    assert (s<=1+1e-8).all()
    return am,bm,aw@u,bw@vt.T,s,ae,be


def map_scores(y,p,mean):
    error=np.square(y-p).mean(0)
    reference=np.square(y-mean).mean(0)
    variance=y.var(0)
    return dict(n=len(y),mse=float(error.sum()),mean_reference=float(reference.sum()),variance=float(variance.sum()),
        skill_train_mean=1-float(error.sum()/reference.sum()) if reference.sum()>0 else np.nan,
        r2_within_group=1-float(error.sum()/variance.sum()) if variance.sum()>0 else np.nan,
        mse_by_coordinate=json.dumps(error.tolist()),variance_by_coordinate=json.dumps(variance.tolist()))


def run(root):
    out=root/'mechanism_v4/on_data';out.mkdir(exist_ok=True)
    if (out/'START.json').exists():raise RuntimeError('Preserve existing on-data audit')
    (out/'parts').mkdir(exist_ok=True);fits=checkpoint_list(root)
    paths=[HERE/'ON_DATA_SPEC.md',Path(__file__),HERE/'allocation.py',HERE/'gate_audit.py',
           Path(affine_fit.__code__.co_filename),Path(guard.__code__.co_filename),
           root/'data/raw/hca_observations.csv.gz']
    paths += [root/n for n in ['results/main_fits_v1/SUMMARY.json','amendment_v2/zero/SUMMARY.json',
                               'amendment_v3/temporal/SUMMARY.json']]
    pcafiles={}
    for a in fits:
        f,s,c=a['fold'],a['seed'],a['condition']
        p=root/(f'amendment_v2/zero_pca/f{f}_s{s}.npz' if c=='zero' else
                f'results/main_fits_v1/f{f}_s{s}_d8_{c}_linear/pca_reference.npz')
        pcafiles[f,s,c]=p;paths += [root/a['checkpoint'],p]
    for f in range(3):
        data=root/f'data/processed/fold_{f}'
        paths += [data/n for n in ['expression_log1p.npz','partitions.npz','manifest.json']]
        paths += [data/f'samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    group=np.where(labels=='cDC2','cDC2',np.where(labels=='Pre-cDC','Pre-cDC','other'))
    records=[];correlations=[];spectra=[]
    for fold in range(3):
        data=root/f'data/processed/fold_{fold}'
        x=sparse.load_npz(data/'expression_log1p.npz').astype(float)
        part=np.load(data/'partitions.npz');test=part['test']
        meta=json.loads((data/'manifest.json').read_text())
        for a in [z for z in fits if z['fold']==fold]:
            start=len(records);startc=len(correlations)
            train=np.load(data/f"samples_seed_{a['seed']}.npz")['low']
            assert len(train)==20000 and not set(donors[train])&set(donors[test])
            U=basis(np.load(root/a['checkpoint'])['W'].astype(float))
            V=basis(np.load(pcafiles[fold,a['seed'],a['condition']])['W'].astype(float))
            za=np.asarray(x[train]@U.T);zp=np.asarray(x[train]@V.T)
            ta=np.asarray(x[test]@U.T);tp=np.asarray(x[test]@V.T)
            ab,abi,_=affine_fit(za,zp);ba,bai,_=affine_fit(zp,za)
            predictions={'AE_to_PCA':(tp,ta@ab+abi,zp.mean(0)),
                         'PCA_to_AE':(ta,tp@ba+bai,za.mean(0))}
            am,bm,aw,bw,s,ae,be=cca(za,zp)
            ca=(ta-am)@aw;cb=(tp-bm)@bw
            ident={k:a[k] for k in ['fold','seed','model','condition','epoch']}
            spectrum=ident|dict(gene_angle_cosines=np.linalg.svd(U@V.T,compute_uv=False).tolist(),
                cca_train=s.tolist(),ae_code_eigenvalues=ae.tolist(),pca_code_eigenvalues=be.tolist())
            spectra.append(spectrum)
            for donor in meta['test_donors']:
                for population in ['all','cDC2','Pre-cDC','other']:
                    use=(donors[test]==donor)
                    if population!='all':use &= group[test]==population
                    assert use.sum()>1
                    for direction,(truth,pred,mean) in predictions.items():
                        records.append(ident|dict(donor=donor,population=population,direction=direction)|map_scores(truth[use],pred[use],mean))
                    for mode in range(len(s)):
                        y,p=ca[use,mode],cb[use,mode]
                        denom=float(y.std()*p.std())
                        correlations.append(ident|dict(donor=donor,population=population,mode=mode,
                            train_correlation=float(s[mode]),heldout_correlation=float(np.mean((y-y.mean())*(p-p.mean()))/denom) if denom>0 else np.nan))
            name=f"f{fold}_s{a['seed']}_{a['model']}_{a['condition']}_e{a['epoch']}"
            pd.DataFrame(records[start:]).to_csv(out/'parts'/f'{name}.csv',index=False)
            pd.DataFrame(correlations[startc:]).to_csv(out/'parts'/f'{name}_cca.csv',index=False)
            np.savez_compressed(out/'parts'/f'{name}_maps.npz',ae_to_pca=ab,ae_to_pca_intercept=abi,
                pca_to_ae=ba,pca_to_ae_intercept=bai,cca_ae=aw,cca_pca=bw,ae_mean=am,pca_mean=bm,training_rows=train)
            print(json.dumps(ident|dict(status='mapped')),flush=True)
    pd.DataFrame(records).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(correlations).to_csv(out/'canonical_correlations.csv',index=False)
    save(out/'spectra.json',spectra)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),checkpoints=len(spectra),rows=len(records),input_hashes=hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):run(guard(a.root))
