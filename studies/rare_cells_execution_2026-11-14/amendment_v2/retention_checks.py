"""Population-specific references and nonnegative affine-decoder control."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from common import digest, guard, now, save
from decoder_controls import affine_fit


def run(root,source):
    out=root/f'amendment_v2/retention_{source}';out.mkdir(parents=True,exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Retain completed diagnostic')
    (out/'coefficients').mkdir(exist_ok=True)
    main=root/('results/main_fits_v1/SUMMARY.json' if source=='original' else 'amendment_v2/zero/SUMMARY.json')
    fits=json.loads(main.read_text())['fits']
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    references,errors,checks=[],[],[];start=time.monotonic()
    for fold in range(3):
        folder=root/f'data/processed/fold_{fold}';x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        parts=np.load(folder/'partitions.npz');meta=json.loads((folder/'manifest.json').read_text())
        markers=np.asarray(meta['panel_local']['cDC2']);genes=pd.read_csv(folder/'genes.csv',index_col=0)
        natural_target=parts['train'][labels[parts['train']]=='cDC2']
        target_mean=np.asarray(x[natural_target][:,markers].mean(0)).ravel()
        population_mean=np.load(folder/'training_reference_mean.npy')[markers]
        test=parts['test'];truth=x[test][:,markers].toarray()
        for donor in meta['test_donors']:
            for population in ['all','cDC2']:
                mask=donors[test]==donor
                if population=='cDC2':mask &= labels[test]=='cDC2'
                yy=truth[mask]
                for k,j in enumerate(markers):
                    references.append({'fold':fold,'donor':donor,'population':population,
                        'gene_id':str(genes.index[j]),'gene':str(genes.gene_symbols.iloc[j]),
                        'n':len(yy),'test_mean':yy[:,k].mean(),'test_variance':yy[:,k].var(),
                        'population_mean_mse':np.square(yy[:,k]-population_mean[k]).mean(),
                        'training_target_mean_mse':np.square(yy[:,k]-target_mean[k]).mean()})
        for fit in [f for f in fits if f['fold']==fold]:
            a=np.load(root/fit['run']/'checkpoint_0400.npz');W,b=a['W'].astype(float),a['b'].astype(float)
            if source=='original':
                sample=np.load(folder/f"samples_seed_{fit['seed']}.npz");rows=sample[fit['condition']]
                weights=sample['weights'] if fit['condition']=='weighted' else None
            else:
                rows=np.load(root/f"amendment_v2/zero/f{fold}_s{fit['seed']}_samples.npz")['zero'];weights=None
            z=x[rows]@W.T;y=x[rows][:,markers].toarray()
            coef,intercept,diag=affine_fit(z,y,weights)
            coeffile=out/'coefficients'/f"{Path(fit['run']).name}.npz"
            np.savez_compressed(coeffile,coef=coef,intercept=intercept,markers=markers)
            zz=x[test]@W.T;pre=zz@W[:,markers]+b[markers];affine=zz@coef+intercept
            preds={'original':np.maximum(pre,0) if fit['model']=='relu' else pre,
                   'without_relu':pre,'affine_refit':affine,'affine_clipped':np.maximum(affine,0)}
            identity={k:fit[k] for k in ['fold','seed','width','model','condition']}
            for decoder,pred in preds.items():
                for donor in meta['test_donors']:
                    for population in ['all','cDC2']:
                        mask=donors[test]==donor
                        if population=='cDC2':mask &= labels[test]=='cDC2'
                        mse=np.square(pred[mask]-truth[mask]).mean(0)
                        for k,j in enumerate(markers):errors.append(identity|{'decoder':decoder,
                            'donor':donor,'population':population,'gene_id':str(genes.index[j]),
                            'gene':str(genes.gene_symbols.iloc[j]),'mse':mse[k]})
            checks.append(identity|diag|{'coefficient_sha256':digest(coeffile)})
            print(json.dumps({'retention_reference_check':fit['run']}),flush=True)
    er,ref=pd.DataFrame(errors),pd.DataFrame(references)
    joined=er.merge(ref,on=['fold','donor','population','gene_id','gene'],validate='many_to_one')
    assert len(joined)==len(er)
    for metric,denom in [('original_skill','population_mean_mse'),('target_mean_skill','training_target_mean_mse'),('within_population_R2','test_variance')]:
        assert (joined[denom]>0).all()
        joined[metric]=1-joined.mse/joined[denom]
    pivot=joined.pivot(index=['fold','seed','width','model','condition','donor','population','gene_id'],columns='decoder',values='mse')
    assert (pivot.affine_clipped<=pivot.affine_refit+1e-10).all()
    joined.to_csv(out/'donor_gene_scores.csv',index=False)
    ref.to_csv(out/'references.csv',index=False);save(out/'coefficients.json',checks)
    save(out/'SUMMARY.json',{'status':'complete','utc':now(),'source':source,'fits':len(fits),'seconds':time.monotonic()-start,
        'script_sha256':digest(__file__),'spec_sha256':digest(Path(__file__).with_name('RETENTION_ADDENDUM.md'))})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',choices=['original','zero'],default='original');a=p.parse_args()
    with threadpool_limits(limits=2):run(guard(a.root),a.source)
