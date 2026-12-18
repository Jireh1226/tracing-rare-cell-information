"""Completion-gated raw prediction replay; no producer imports or refitting."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

ROOT=Path('/work/rare-cell-study')

def run():
    base=ROOT/'mechanism_v5';out=base/'named_scores'
    assert json.loads((base/'NAMED_DONE.json').read_text())['status']=='complete'
    receipt=json.loads((out/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    def digest(path):
        h=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(1048576),b''):h.update(block)
        return h.hexdigest()
    for name,h in receipt['input_hashes'].items():assert digest(ROOT/name)==h,name
    for name,h in receipt['part_hashes'].items():assert digest(out/name)==h,name
    obs=pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    data=ROOT/'data/processed/fold_0';x=sparse.load_npz(data/'expression_log1p.npz').astype(float)
    part=np.load(data/'partitions.npz');meta=json.loads((data/'manifest.json').read_text())
    genes=pd.read_csv(data/'genes.csv',index_col=0).gene_symbols.to_numpy();markers=np.array(meta['panel_local']['cDC2'])
    indices=np.array([np.flatnonzero(genes==n).item() for n in ['CLEC10A','CD1C']]);positions=[np.flatnonzero(markers==k).item() for k in indices]
    saved=np.load(out/'assignments/f0_s0.npz');rr=saved['readout_rows'];tt=saved['test_rows']
    np.testing.assert_array_equal(rr,np.load(base/'readout_pool/fold_0.npz')['n500'])
    np.testing.assert_array_equal(tt,part['test'][labels[part['test']]=='cDC2'])
    np.testing.assert_array_equal(indices,saved['indices']);assert len(rr)==500
    for s in range(5):assert not np.isin(rr,np.load(data/f'samples_seed_{s}.npz')['low']).any()
    assert not set(donors[rr])&set(donors[tt])
    for role,rows,name in [(0,rr,'readout'),(1,tt,'test')]:
        for rep in range(10):
            for j in range(2):
                rng=np.random.default_rng(np.random.SeedSequence([947219,0,0,role,j,rep]));expected=np.arange(len(rows))
                for d in sorted(set(donors[rows])):
                    ix=np.flatnonzero(donors[rows]==d);expected[ix]=rng.permutation(ix)
                np.testing.assert_array_equal(saved[name][rep,j],expected)
    xr=x[rr].toarray();xt=x[tt].toarray();weights=np.zeros(len(rr))
    for d in np.unique(donors[rr]):
        ix=donors[rr]==d;weights[ix]=1/(len(np.unique(donors[rr]))*ix.sum())
    def center(v):
        v=v.copy()
        for d in np.unique(donors[rr]):
            ix=donors[rr]==d;v[ix]-=v[ix].mean(0)
        return v
    max_error=0.;max_normal=0.;checked=0;coefficients=0
    def check(a,b):
        nonlocal max_error
        np.testing.assert_allclose(a,b,atol=2e-10,rtol=2e-9,equal_nan=True)
        if np.isfinite(a) and np.isfinite(b):max_error=max(max_error,abs(float(a)-float(b)))
    for training in ['factual','shuffled']:
        for priority in [0,1]:
            name=f'f0_s0_{training}_p{priority}';cf=np.load(out/'parts'/f'{name}.npz')
            raw=pd.read_csv(out/'parts'/f'{name}.csv.gz')
            path=base/(f'output_loss/f0_s0_m{priority}_c0' if training=='factual' else f'named_correlation/f0_s0_m{priority}')
            cp=np.load(path/'checkpoint_0400.npz');W,b=cp['W'].astype(float),cp['b'].astype(float);Q=cf['Q']
            np.testing.assert_allclose(Q@Q.T,np.eye(8),atol=1e-12);np.testing.assert_allclose(W@Q.T@Q,W,atol=1e-12)
            for rep in [-1]+list(range(10)):
                ar=xr.copy();at=xt.copy()
                if rep>=0:
                    for j,k in enumerate(indices):ar[:,k]=xr[saved['readout'][rep,j],k];at[:,k]=xt[saved['test'][rep,j],k]
                # Full expression multiplication independently reconstructs hybrid codes.
                zr=ar@Q.T;zt=at@Q.T;original=np.maximum((at@W.T)@W[:,indices]+b[indices],0)
                for j,(k,pos) in enumerate(zip(indices,positions)):
                    y=ar[:,k];predictions={'original':original[:,j]}
                    for mode in ['full','context']:
                        keep=np.ones(x.shape[1],bool)
                        if mode=='context':keep[k]=False
                        train=ar[:,keep]@Q[:,keep].T;test=at[:,keep]@Q[:,keep].T
                        beta=cf[f'r{rep}_j{pos}_{mode}_beta'].ravel();intercept=float(cf[f'r{rep}_j{pos}_{mode}_intercept'].item())
                        dz,dy=center(train),center(y);residual=dz.T@(weights*(dz@beta-dy))
                        mean_residual=weights@(train@beta+intercept-y)
                        max_normal=max(max_normal,float(np.max(np.abs(residual))),abs(float(mean_residual)))
                        np.testing.assert_allclose(residual,0,atol=2e-11);np.testing.assert_allclose(mean_residual,0,atol=2e-11)
                        predictions[mode]=test@beta+intercept;coefficients+=1
                    for mode,pred in predictions.items():
                        for donor in meta['test_donors']:
                            ix=donors[tt]==donor;y=at[ix,k];p=pred[ix];ref=xt[ix,k].var();err=y-p
                            variance=y.var();ev=err.var();cov=np.mean((y-y.mean())*(p-p.mean()));gain=2*cov-p.var()
                            stats=dict(n=len(y),mse=np.mean(err**2),bias_squared=err.mean()**2,variance_sum=variance,
                                reference_variance_sum=ref,error_variance_sum=ev,prediction_variance_sum=p.var(),covariance_sum=cov,
                                variation_gain=gain,variation_skill=gain/ref if ref>0 else np.nan,centered_r2=1-ev/variance if variance>0 else np.nan)
                            row=raw[(raw.rep==rep)&(raw.gene==genes[k])&(raw['mode']==mode)&(raw.donor==donor)]
                            assert len(row)==1
                            for key,value in stats.items():check(value,row.iloc[0][key])
                            checked+=1
    return dict(status='PASS',scope='Fold0 seed0, four training/objective corners, both named genes, all11 evaluation repetitions, three donors',
        raw_score_rows=checked,saved_readout_normal_equations=coefficients,
        independently_regenerated_assignment_streams=40,input_hashes_checked=len(receipt['input_hashes']),
        part_hashes_checked=len(receipt['part_hashes']),max_absolute_discrepancy=max_error,max_normal_equation_residual=max_normal,
        no_training_or_predictive_fits=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):print(json.dumps(run(),indent=2))
