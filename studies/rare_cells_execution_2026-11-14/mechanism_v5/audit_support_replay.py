"""Read-only independent replay of saved support-grid coefficients; no refitting."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

ROOT=Path('/work/rare-cell-study')

def run():
    base=ROOT/'mechanism_v5';out=base/'support_scores'
    assert json.loads((base/'SUPPORT_DONE.json').read_text())['status']=='complete'
    receipt=json.loads((out/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    def digest(p):
        h=hashlib.sha256()
        with p.open('rb') as stream:
            for block in iter(lambda:stream.read(1048576),b''):h.update(block)
        return h.hexdigest()
    for path,h in receipt['input_hashes'].items():assert digest(ROOT/path)==h,path
    obs=pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels=obs.AuthorCellType.to_numpy();donors=obs.donor_id.to_numpy()
    folder=ROOT/'data/processed/fold_0';x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
    parts=np.load(folder/'partitions.npz');meta=json.loads((folder/'manifest.json').read_text())
    markers=np.array(meta['panel_local']['cDC2']);genes=pd.read_csv(folder/'genes.csv',index_col=0)
    rr=parts['probe'][labels[parts['probe']]=='cDC2'];tt=parts['test'][labels[parts['test']]=='cDC2']
    assert len(rr)==100 and not set(donors[rr])&set(donors[tt])
    def weights(rows):
        ds,counts=np.unique(donors[rows],return_counts=True)
        lookup=dict(zip(ds,counts));return np.array([1/(len(ds)*lookup[d]) for d in donors[rows]])
    w=weights(rr);yr=x[rr][:,markers].toarray();yt=x[tt][:,markers].toarray()
    low=np.load(folder/'samples_seed_0.npz')['low'];refrows=low[labels[low]=='cDC2']
    ref=weights(refrows)@x[refrows][:,markers].toarray()
    raw=pd.read_csv(out/'scores.csv');geo=pd.read_csv(out/'geometry.csv')
    rowsfile=np.load(base/'support_mass/f0_s0_rows.npz')
    max_error=0.;normal_residual=0.;checked=0;geometry_checked=0;coefs_checked=0
    def check(a,b):
        nonlocal max_error
        np.testing.assert_allclose(a,b,atol=2e-10,rtol=2e-9,equal_nan=True)
        if np.isfinite(a) and np.isfinite(b):max_error=max(max_error,abs(float(a)-float(b)))
    for support in [100,1000]:
        assert not np.isin(rr,rowsfile[f'support{support}']).any()
        for tag,mass in [('005',.005),('05',.05)]:
            name=f'f0_s0_support{support}_mass{tag}';saved=np.load(out/'parts'/f'{name}.npz')
            info=json.loads((out/'parts'/f'{name}.json').read_text())
            np.testing.assert_array_equal(saved['readout_rows'],rr);np.testing.assert_array_equal(saved['test_rows'],tt)
            np.testing.assert_allclose(info['reference_mean'],ref,atol=1e-14)
            Q=saved['Q'];cp=np.load(base/'support_mass'/name/'checkpoint_0400.npz')
            W,b=cp['W'].astype(float),cp['b'].astype(float)
            np.testing.assert_allclose(Q@Q.T,np.eye(8),atol=1e-12)
            np.testing.assert_allclose(W@Q.T@Q,W,atol=1e-12)
            original=np.maximum((x[tt]@W.T)@W[:,markers]+b[markers],0)
            gram=W@W.T;norm=np.sum(W*W,axis=0)
            dd=norm**2/np.sum(W*(gram@W),axis=0);pp=np.sum(Q*Q,axis=0)
            for j,k in enumerate(markers):
                gene=str(genes.gene_symbols.iloc[k]);y=yr[:,j]
                gr=geo[(geo.fold==0)&(geo.seed==0)&(geo.support==support)&(geo.mass==mass)&(geo.gene==gene)].iloc[0]
                for key,value in [('D',dd[k]),('leverage',pp[k]),('spectral_factor',dd[k]/pp[k])]:check(value,gr[key])
                geometry_checked+=1
                predictions={'original':original[:,j]}
                for mode in ['full','context']:
                    mask=np.ones(x.shape[1],dtype=bool)
                    if mode=='context':mask[k]=False
                    # Disjoint input-column multiplication, not producer's subtraction.
                    train=x[rr][:,mask]@Q[:,mask].T;test=x[tt][:,mask]@Q[:,mask].T
                    beta=saved[f'j{j}_{mode}_beta'].ravel();intercept=float(saved[f'j{j}_{mode}_intercept'].item())
                    error=train@beta+intercept-y
                    residual=np.r_[w@error,train.T@(w*error)]
                    normal_residual=max(normal_residual,float(np.max(np.abs(residual))))
                    np.testing.assert_allclose(residual,0,atol=2e-11)
                    predictions[mode]=test@beta+intercept;coefs_checked+=1
                for mode,pred in predictions.items():
                    for donor in meta['test_donors']:
                        select=donors[tt]==donor;y=yt[select,j];p=pred[select];positive=y>0;pi=positive.mean()
                        stats=dict(n=len(y),n_positive=positive.sum(),n_zero=(~positive).sum(),
                            mse=np.mean((y-p)**2),reference_mse=np.mean((y-ref[j])**2),bias_squared=(p.mean()-y.mean())**2,
                            positive_mse=np.mean((y[positive]-p[positive])**2) if positive.any() else np.nan,
                            zero_mse=np.mean(p[~positive]**2) if (~positive).any() else np.nan,
                            variation_gain=2*np.mean((y-y.mean())*(p-p.mean()))-p.var())
                        stats['amplitude']=pi*(2*np.mean((y[positive]-y[positive].mean())*(p[positive]-p[positive].mean()))-p[positive].var()) if positive.any() else 0.
                        stats['zero_penalty']=-(1-pi)*p[~positive].var() if (~positive).any() else 0.
                        delta=p[positive].mean()-p[~positive].mean() if positive.any() and (~positive).any() else 0.
                        stats['separation']=pi*(1-pi)*(2*y[positive].mean()*delta-delta**2) if positive.any() and (~positive).any() else 0.
                        row=raw[(raw.fold==0)&(raw.seed==0)&(raw.support==support)&(raw.mass==mass)&(raw.gene==gene)&(raw['mode']==mode)&(raw.donor==donor)]
                        assert len(row)==1
                        for key,value in stats.items():check(value,row.iloc[0][key])
                        checked+=1
    return dict(status='PASS',scope='Fold 0 seed 0, all four corners, all 20 markers, three held-out donors; no fitting.',
        score_rows_replayed=checked,geometry_rows_recomputed=geometry_checked,saved_affine_coefficients_checked=coefs_checked,
        max_absolute_discrepancy=max_error,max_normal_equation_residual=normal_residual,
        scoring_input_hashes_verified=len(receipt['input_hashes']),no_predictive_fits_or_training=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):print(json.dumps(run(),indent=2))
