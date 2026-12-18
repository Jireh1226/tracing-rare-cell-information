"""Affine refit and explicit controls separating nonlinear from correlated codes."""
import argparse
from pathlib import Path
import sys
import json
import time

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from common import digest, geometry, guard, save, now


def affine_fit(z,y,weights=None):
    z,y=np.asarray(z,dtype=float),np.asarray(y,dtype=float)
    w=np.ones(len(z)) if weights is None else np.asarray(weights,dtype=float)
    mz,my=np.average(z,axis=0,weights=w),np.average(y,axis=0,weights=w)
    a=(z-mz)*np.sqrt(w[:,None]);b=(y-my)*np.sqrt(w[:,None])
    coef,_,rank,s=np.linalg.lstsq(a,b,rcond=None)
    intercept=my-mz@coef
    return coef,intercept,{'rank':int(rank),'singular_values':s.tolist()}


def analytical():
    triangle=np.array([[1.,-.5,-.5],[0,np.sqrt(3)/2,-np.sqrt(3)/2]])
    cases=[('dedicated',np.eye(3),np.vstack([np.zeros((1,3)),.5*np.eye(3),np.eye(3)])),
           ('nonlinear_triangle_variable_amplitude',triangle,np.vstack([np.zeros((1,3)),.5*np.eye(3),np.eye(3)])),
           ('triangle_fixed_vertices_affine_counterexample',triangle,np.eye(3)),
           ('correlated_linear_pooling',np.array([[1.,1.]])/np.sqrt(2),np.array([[0.,0.],[.5,.5],[1.,1.]])),
           ('neglect',np.array([[0.,1.]]),np.vstack([np.zeros((1,2)),.5*np.eye(2),np.eye(2)]))]
    result=[]
    for name,W,x in cases:
        z=x@W.T
        c,b,diag=affine_fit(z,x)
        relu=np.maximum(z@W,0);lin=z@c+b
        result.append({'case':name,'D':geometry(W,np.arange(W.shape[1]))['D'],
            'relu_mse':np.square(relu-x).mean(0),'affine_mse':np.square(lin-x).mean(0),
            'linear_fit':diag})
    assert np.max(result[1]['relu_mse'])<1e-20 and np.min(result[1]['affine_mse'])>.005
    assert np.max(result[2]['affine_mse'])<1e-20
    assert np.max(result[3]['affine_mse'])<1e-20
    assert result[4]['relu_mse'][0]>.1
    return result


def run(root,source):
    out=root/f'amendment_v2/decoder_{source}'
    out.mkdir(parents=True,exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Decoder analysis already completed')
    save(out/'analytic_controls.json',analytical())
    fitpath=root/('results/main_fits_v1/SUMMARY.json' if source=='original' else 'amendment_v2/zero/SUMMARY.json')
    fits=json.loads(fitpath.read_text())['fits']
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    errors,checks=[],[];start=time.monotonic()
    for fold in range(3):
        folder=root/f'data/processed/fold_{fold}'
        x=sparse.load_npz(folder/'expression_log1p.npz').astype(np.float64)
        parts=np.load(folder/'partitions.npz')
        meta=json.loads((folder/'manifest.json').read_text())
        markers=np.asarray(meta['panel_local']['cDC2'])
        genes=pd.read_csv(folder/'genes.csv',index_col=0)
        reference=np.load(folder/'training_reference_mean.npy')[markers]
        test=parts['test'];yt=x[test][:,markers].toarray()
        for fit in [r for r in fits if r['fold']==fold]:
            arrays=np.load(root/fit['run']/'checkpoint_0400.npz')
            W,b=arrays['W'].astype(float),arrays['b'].astype(float)
            if source=='original':
                sample=np.load(folder/f"samples_seed_{fit['seed']}.npz")
                train=sample[fit['condition']]
                weights=sample['weights'] if fit['condition']=='weighted' else None
            else:
                train=np.load(root/f"amendment_v2/zero/f{fold}_s{fit['seed']}_samples.npz")['zero'];weights=None
            z=x[train]@W.T;y=x[train][:,markers].toarray()
            coef,intercept,info=affine_fit(z,y,weights)
            original=z@W[:,markers]+b[markers]
            if fit['model']=='relu':original=np.maximum(original,0)
            refit=z@coef+intercept
            # Affine least squares cannot lose to the same preactivation map
            # on its own weighted training objective.
            plain=z@W[:,markers]+b[markers]
            lm=np.average(np.square(refit-y).mean(1),weights=weights)
            pm=np.average(np.square(plain-y).mean(1),weights=weights)
            assert lm<=pm+1e-8
            identity={k:fit[k] for k in ['fold','seed','width','model','condition']}
            checks.append(identity|info|{'refit_train_mse':lm,'preactivation_train_mse':pm,
                'original_train_mse':np.average(np.square(original-y).mean(1),weights=weights)})
            zt=x[test]@W.T
            pre=zt@W[:,markers]+b[markers]
            predictions={'original':np.maximum(pre,0) if fit['model']=='relu' else pre,
                         'without_relu':pre,'affine_refit':zt@coef+intercept}
            for decoder,pred in predictions.items():
                for donor in meta['test_donors']:
                    for population in ['all','cDC2']:
                        mask=donors[test]==donor
                        if population=='cDC2':mask &= labels[test]=='cDC2'
                        mse=np.square(pred[mask]-yt[mask]).mean(0)
                        baseline=np.square(yt[mask]-reference).mean(0)
                        for k,j in enumerate(markers):
                            errors.append(identity|{'decoder':decoder,'donor':donor,'population':population,
                                'gene':str(genes.gene_symbols.iloc[j]),'gene_id':str(genes.index[j]),
                                'mse':mse[k],'baseline_mse':baseline[k],'retention':1-mse[k]/baseline[k]})
            print(json.dumps({'decoder_refit':fit['run']}),flush=True)
    pd.DataFrame(errors).to_csv(out/'donor_gene_errors.csv',index=False)
    save(out/'fit_checks.json',checks)
    save(out/'SUMMARY.json',{'status':'complete','source':source,'fits':len(fits),'seconds':time.monotonic()-start,
        'utc':now(),'script_sha256':digest(__file__),'spec_sha256':digest(Path(__file__).with_name('DECODER_ADDENDUM.md'))})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',choices=['original','zero'],default='original');p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.check:
        analytical();print('Affine counterexample and nonlinear positive control passed')
    else:
        with threadpool_limits(limits=2):run(guard(a.root),a.source)
