"""One-shot exploratory decoder check on existing paired selected models."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import unittest

import numpy as np
from scipy import sparse
from scipy.stats import t
from threadpoolctl import threadpool_limits

ROOT = Path('/work/rare-cell-study')
PRIMARY = ROOT/'primary_resolution_2026-11-15'
HERE = ROOT/'interpretation_extension_2026-11-15'
OUT = HERE/'results'
PRIMARY_SHA = '424035c083b5677681dcaf4e01ae09439b24b4097d9c7b85a1e77d60c9847cd0'
METRICS = ['mse', 'bias_squared', 'centered_error', 'truth_variance',
           'prediction_variance', 'covariance', 'reference_mse',
           'zero_error_contribution', 'positive_error_contribution', 'active_fraction']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def moments(y, p, reference):
    y, p = np.asarray(y, float), np.asarray(p, float)
    assert y.shape == p.shape and y.ndim == 2 and len(y) > 0
    assert np.isfinite(y).all() and np.isfinite(p).all() and (y >= 0).all()
    error = p-y
    yc, pc = y-y.mean(0), p-p.mean(0)
    mse = (error**2).mean(0)
    bias = error.mean(0)**2
    centered = ((error-error.mean(0))**2).mean(0)
    vy, vp, cov = (yc**2).mean(0), (pc**2).mean(0), (yc*pc).mean(0)
    np.testing.assert_allclose(mse, bias+centered, atol=1e-12, rtol=1e-10)
    np.testing.assert_allclose(centered, vy+vp-2*cov, atol=1e-12, rtol=1e-10)
    zero = y == 0; positive = ~zero
    nz, np_ = zero.sum(0), positive.sum(0)
    ez, ep = (error**2*zero).sum(0), (error**2*positive).sum(0)
    cz, cp = ez/len(y), ep/len(y)
    np.testing.assert_allclose(mse, cz+cp, atol=1e-12, rtol=1e-10)
    conditional = lambda a, n: np.divide(a, n, out=np.full(a.shape, np.nan), where=n > 0)
    return dict(mse=mse, bias_squared=bias, centered_error=centered,
        truth_variance=vy, prediction_variance=vp, covariance=cov,
        reference_mse=((y-reference)**2).mean(0), zero_count=nz, positive_count=np_,
        zero_mse=conditional(ez,nz), positive_mse=conditional(ep,np_),
        zero_error_contribution=cz, positive_error_contribution=cp,
        active_fraction=(p > 0).mean(0),
        zero_active_fraction=conditional(((p > 0)*zero).sum(0).astype(float), nz),
        positive_active_fraction=conditional(((p > 0)*positive).sum(0).astype(float), np_))


def ci(x):
    x = np.asarray(x, float)
    assert x.shape == (40,) and np.isfinite(x).all()
    mean, sd = x.mean(), x.std(ddof=1)
    half = t.ppf(.975,39)*sd/np.sqrt(40)
    return dict(n=40,mean=float(mean),sd=float(sd),lower=float(mean-half),upper=float(mean+half))


def run():
    import pandas as pd
    assert Path.cwd().resolve() == ROOT and Path(__file__).resolve().parent == HERE
    assert sha(PRIMARY/'analysis/RESULTS.json') == PRIMARY_SHA
    fits = read(PRIMARY/'FITS_DONE.json'); previous = read(PRIMARY/'analysis/RESULTS.json')
    assert fits['status'] == read(PRIMARY/'DONE.json')['status'] == 'complete'
    assert read(PRIMARY/'INDEPENDENT_AUDIT.json')['status'] == 'PASS'
    lock = read(PRIMARY/'LOCK.json')
    for name, digest in (lock['hashes'] | lock['sample_hashes']).items():
        assert sha(ROOT/name) == digest, name
    selected = [r for r in fits['fits'] if r['condition'] in ['low','weighted']]
    assert len(selected) == 240
    assert {(r['fold'],r['seed'],r['condition']) for r in selected} == {
        (f,s,c) for f in range(3) for s in range(10000,10040) for c in ['low','weighted']}
    inputs = [Path(__file__), HERE/'SPEC.md', PRIMARY/'LOCK.json',PRIMARY/'FITS_DONE.json',
              PRIMARY/'DONE.json',PRIMARY/'INDEPENDENT_AUDIT.json',PRIMARY/'analysis/RESULTS.json',
              ROOT/'data/raw/hca_observations.csv.gz']
    for f in range(3):
        inputs += [ROOT/f'data/processed/fold_{f}'/n for n in
            ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv','training_reference_mean.npy']]
    for r in selected:
        path = ROOT/r['run']/'selected.npz'
        assert sha(path) == r['selected_sha256']
        inputs.append(path)
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in inputs}
    OUT.mkdir(exist_ok=True)
    assert not (OUT/'START.json').exists(), 'Preserve previous attempt; do not overwrite'
    save(OUT/'START.json',dict(utc=datetime.now(timezone.utc).isoformat(),input_hashes=hashes,new_fits=0))
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels, donors = obs.AuthorCellType.to_numpy(), obs.donor_id.to_numpy()
    old = {(r['fold'],r['seed'],r['condition']):r for r in previous['records']}
    records=[]; row_manifest=[]; verification={}; low_checked=0
    for f in range(3):
        folder=ROOT/f'data/processed/fold_{f}'
        parts=np.load(folder/'partitions.npz'); meta=read(folder/'manifest.json')
        rows=parts['test']; panel=np.asarray(meta['panel_local']['cDC2'])
        assert len(panel)==20 and len(np.unique(rows))==len(rows)
        assert not np.intersect1d(rows,parts['train']).size
        assert not np.intersect1d(rows,parts['validation']).size
        assert not np.intersect1d(rows,parts['probe']).size
        matrix=sparse.load_npz(folder/'expression_log1p.npz')[rows].astype(float)
        truth=matrix[:,panel].toarray(); reference=np.load(folder/'training_reference_mean.npy')[panel]
        genes=pd.read_csv(folder/'genes.csv',index_col=0)
        groups=[]
        for donor in meta['test_donors']:
            dmask=donors[rows]==donor
            for group,mask in [('cDC2',labels[rows]=='cDC2'),('Pre-cDC',labels[rows]=='Pre-cDC'),
                               ('remaining',~np.isin(labels[rows],['cDC2','Pre-cDC']))]:
                idx=np.flatnonzero(dmask & mask)
                assert len(idx)>0,(f,donor,group)
                groups.append((donor,group,idx))
                row_manifest.append(dict(fold=f,donor=donor,group=group,n=len(idx),
                    rows_sha256=hashlib.sha256(rows[idx].tobytes()).hexdigest()))
        for fit in sorted([r for r in selected if r['fold']==f],key=lambda r:(r['seed'],r['condition'])):
            with np.load(ROOT/fit['run']/'selected.npz') as data:
                W,b=data['W'].astype(float),data['b'].astype(float)
            assert W.shape==(8,2000) and b.shape==(2000,)
            prediction=np.maximum(np.asarray(matrix@W.T)@W[:,panel]+b[panel],0)
            for donor,group,idx in groups:
                values=moments(truth[idx],prediction[idx],reference)
                if fit['condition']=='low' and group in ['cDC2','Pre-cDC']:
                    saved=old[f,fit['seed'],'low']['donors'][donor]['errors'][
                        'target' if group=='cDC2' else 'reference']
                    assert saved['n']==len(idx)
                    np.testing.assert_allclose(values['mse'],saved['per_gene_mse'],atol=1e-12,rtol=1e-9)
                    np.testing.assert_allclose(values['reference_mse'],saved['per_gene_mean_predictor_mse'],atol=1e-12,rtol=1e-9)
                    np.testing.assert_allclose(1-values['mse'].mean()/values['reference_mse'].mean(),
                                               saved['retention_score'],atol=1e-12,rtol=1e-9)
                    low_checked+=1
                if fit['seed'] in [10000,10039]:
                    key=f'f{f}_s{fit["seed"]}_{fit["condition"]}_{donor}_{group}'
                    chosen=idx[:64]
                    verification[key+'_rows']=rows[chosen]
                    verification[key+'_truth']=truth[chosen]
                    verification[key+'_prediction']=prediction[chosen]
                for j,k in enumerate(panel):
                    record=dict(fold=f,seed=fit['seed'],condition=fit['condition'],donor=donor,group=group,
                        marker_index=j,gene_id=str(genes.index[k]),symbol=str(genes.iloc[k].gene_symbols),n=len(idx))
                    for key,array in values.items():
                        value=float(array[j]);record[key]=value if np.isfinite(value) else None
                    records.append(record)
            print(json.dumps(dict(completed_fold=f,seed=fit['seed'],condition=fit['condition'])),flush=True)
    assert low_checked==640 and len(records)==38400
    assert len(row_manifest)==24 and len({r['donor'] for r in row_manifest})==8
    table=pd.DataFrame(records)
    keys=['fold','seed','condition','donor','group']
    assert (table.groupby(keys).size()==20).all()
    donor=table.groupby(keys,as_index=False)[METRICS].mean()
    assert (donor.groupby(['seed','condition','group']).size()==8).all()
    assert (donor.groupby(['seed','condition','group']).donor.nunique()==8).all()
    levels=donor.groupby(['seed','condition','group'],as_index=False)[METRICS].mean()
    levels['aggregation']='equal_donor'
    fold=donor.groupby(['fold','seed','condition','group'],as_index=False)[METRICS].mean()
    sensitivity=fold.groupby(['seed','condition','group'],as_index=False)[METRICS].mean()
    sensitivity['aggregation']='equal_fold'
    levels=pd.concat([levels,sensitivity],ignore_index=True)
    low=levels[levels.condition=='low'].set_index(['aggregation','group','seed'])[METRICS]
    weighted=levels[levels.condition=='weighted'].set_index(['aggregation','group','seed'])[METRICS]
    assert low.index.equals(weighted.index)
    differences=(weighted-low).reset_index()
    np.testing.assert_allclose(differences.mse,differences.bias_squared+differences.centered_error,atol=1e-12)
    np.testing.assert_allclose(differences.truth_variance,0,atol=1e-14)
    summary=[]
    for (aggregation,group),a in differences.groupby(['aggregation','group']):
        assert sorted(a.seed)==list(range(10000,10040))
        for metric in METRICS:
            summary.append(dict(aggregation=aggregation,group=group,metric=metric)|ci(a[metric]))
    for name,frame in [('gene_records',table),('donor_levels',donor),('fold_levels',fold),
                       ('seed_levels',levels),('seed_differences',differences)]:
        frame.to_csv(OUT/(name+'.csv'),index=False)
    np.savez_compressed(OUT/'verification_predictions.npz',**verification)
    save(OUT/'evaluation_rows.json',row_manifest)
    for name,digest in hashes.items():assert sha(ROOT/name)==digest,name
    save(OUT/'RESULTS.json',dict(status='complete',scope='Exploratory original-decoder function; not information or causal mediation',
        models=240,seeds=40,gene_records=len(table),low_arm_records_reproduced=low_checked,
        undefined_zero_strata=int(table.zero_mse.isna().sum()),
        undefined_positive_strata=int(table.positive_mse.isna().sum()),summary=summary,input_hashes=hashes,new_fits=0))
    save(OUT/'DONE.json',dict(status='complete',utc=datetime.now(timezone.utc).isoformat(),
        results_sha256=sha(OUT/'RESULTS.json'),script_sha256=sha(Path(__file__)),new_fits=0))
    print(json.dumps(dict(status='complete',models=240,low_arm_records_reproduced=low_checked)),flush=True)


class Fixtures(unittest.TestCase):
    def test_constant_and_mean_shift(self):
        y=np.array([[0.,1.],[2.,3.],[4.,5.]])
        a=moments(y,np.broadcast_to(y.mean(0),y.shape),np.zeros(2))
        np.testing.assert_allclose(a['bias_squared'],0)
        np.testing.assert_allclose(a['centered_error'],a['truth_variance'])
        b=moments(y,y+2,np.zeros(2))
        np.testing.assert_allclose(b['mse'],4);np.testing.assert_allclose(b['centered_error'],0)

    def test_noise_shrinkage_counterexample(self):
        y=np.array([[1.],[3.],[1.],[3.]])
        noisy=np.array([[1.],[1.],[3.],[3.]])
        a=moments(y,noisy,np.zeros(1));b=moments(y,np.full_like(y,2),np.zeros(1))
        self.assertLess(b['centered_error'][0],a['centered_error'][0])
        self.assertEqual(a['covariance'][0],b['covariance'][0])

    def test_singletons_and_empty_strata(self):
        a=moments(np.array([[0.,2.]]),np.array([[1.,1.]]),np.zeros(2))
        self.assertTrue(np.isnan(a['positive_mse'][0]))
        self.assertTrue(np.isnan(a['zero_mse'][1]))
        np.testing.assert_allclose(a['centered_error'],0)

    def test_opposing_donor_biases(self):
        y=np.array([[1.],[2.]])
        a=moments(y,y+1,np.zeros(1));b=moments(y,y-1,np.zeros(1))
        self.assertEqual((a['bias_squared']+b['bias_squared'])[0]/2,1)
        pooled=moments(np.r_[y,y],np.r_[y+1,y-1],np.zeros(1))
        self.assertEqual(pooled['bias_squared'][0],0)

    def test_forward(self):
        rng=np.random.default_rng(7)
        x=rng.random((25,7));W=rng.normal(size=(3,7));b=rng.normal(size=7);panel=np.array([1,4,6])
        a=np.maximum((sparse.csr_matrix(x)@W.T)@W[:,panel]+b[panel],0)
        c=np.maximum(x@(W.T@W)[:,panel]+b[panel],0)
        np.testing.assert_allclose(a,c,atol=1e-12)
        moments(x[:,panel],a,np.zeros(3))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.self_test:
            result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Fixtures))
            raise SystemExit(0 if result.wasSuccessful() else 1)
        run()
