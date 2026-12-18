"""Final source, sampling, synthetic and aggregation audit for the amendment."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits

from common import digest,guard,now,save
from run_synthetic import generated,measure


def main(root):
    a=root/'amendment_v2';checks={}
    lock=json.loads((a/'zero/lock.json').read_text())
    for path,h in lock['sources'].items():assert digest(root/path)==h,path
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels=obs.AuthorCellType.to_numpy()
    for r in lock['samples']:
        path=root/r['path'];assert digest(path)==r['sha256']
        sample=np.load(path);zero,low=sample['zero'],sample['original_low']
        parts=np.load(root/f"data/processed/fold_{r['fold']}/partitions.npz")
        assert len(zero)==20000==len(set(zero.tolist()))
        assert (labels[zero]!='cDC2').all()
        assert set(low[labels[low]!='cDC2'])<=set(zero)
        assert set(zero)<=set(parts['train'])
        assert not set(zero)&set(np.concatenate([parts['probe'],parts['validation'],parts['test']]))
    checks['zero_sample_manifests']=15
    fits=json.loads((a/'zero/SUMMARY.json').read_text())['fits'];assert len(fits)==45
    assert len({(r['fold'],r['seed'],r['width'],r['model']) for r in fits})==45
    for r in fits:
        path=root/r['run'];cfg=json.loads((path/'config.json').read_text())
        assert cfg['metadata']['amendment_lock']==digest(a/'zero/lock.json')
        assert cfg['train_shape']==[20000,2000] and cfg['device']=='cpu'
        assert r['steps']==16000 and digest(path/'selected.npz')==r['selected_sha256']
        history=[json.loads(l) for l in (path/'history.jsonl').read_text().splitlines()]
        assert len(history)==401
        assert r['best_epoch']==int(np.argmin([v['validation_mse'] for v in history]))
    checks['zero_fit_and_checkpoint_checks']=45
    pca=json.loads((a/'zero_pca/SUMMARY.json').read_text())['records']
    gaps=[]
    for r in pca:
        fit=next(f for f in fits if f['fold']==r['fold'] and f['seed']==r['seed'] and f['model']=='linear')
        gap=(fit['final_train_mse']-r['train_mse'])/(r['mean_train_mse']-r['train_mse'])
        assert gap>=-1e-6
        gaps.append(float(gap))
    checks['zero_linear_relative_excess_over_PCA_range']=[min(gaps),max(gaps)]
    # All original main models remain unchanged.
    original=json.loads((root/'results/main_fits_v1/SUMMARY.json').read_text())['fits']
    for r in original:assert digest(root/r['run']/'selected.npz')==r['selected_sha256']
    checks['original_selected_models_unchanged']=len(original)
    raw=json.loads((root/'manifests/raw_cache.json').read_text())
    for key,name in [('counts_sha256','hca_counts.npz'),('obs_sha256','hca_observations.csv.gz'),('genes_sha256','gene_metadata.csv.gz')]:
        assert digest(root/'data/raw'/name)==raw[key]
    checks['immutable_raw_hashes']=3
    original_sources=json.loads((root/'manifests/gpu1_recovery_source_lock.json').read_text())
    for path,h in original_sources.items():assert digest(root/path)==h,path
    checks['original_locked_sources_unchanged']=len(original_sources)
    synthetic=json.loads((a/'synthetic/SUMMARY.json').read_text())
    assert synthetic['fits']==180 and len(synthetic['records'])==540
    for r in synthetic['records']:
        name=f"s{r['seed']}_{r['regime']}_d{r['width']}_{r['condition']}_{'relu' if r['relu'] else 'linear'}"
        path=a/'synthetic/fits'/name
        checkpoint='selected.npz' if r['checkpoint']=='selected' else f"checkpoint_{int(r['checkpoint']):04d}.npz"
        z=np.load(path/checkpoint);data=generated(r['seed'],r['regime'])
        x=data['test'].astype(float);W,b=z['W'].astype(float),z['b'].astype(float)
        y=x@W.T@W+b
        if r['relu']:y=np.maximum(y,0)
        R=1-np.square(y-x).mean(0)/np.square(x-.025).mean(0)
        np.testing.assert_allclose(R,r['retention'],rtol=1e-10,atol=1e-12)
    checks['synthetic_metric_records']=540
    replays=0
    for seed in range(5):
        for width in [8,32]:
            for condition in ['high','low']:
                new=np.load(a/f'synthetic/fits/s{seed}_independent_d{width}_{condition}_relu/selected.npz')
                old=np.load(root/f'results/synthetic_reference_v1/s{seed}_d{width}_{condition}/selected.npz')
                for k in old.files:np.testing.assert_array_equal(new[k],old[k])
                replays+=1
    checks['original_synthetic_fits_reproduced_exactly']=replays
    integrated=json.loads((a/'integrated/SUMMARY.json').read_text())
    n=0
    for key,records in integrated.items():
        if not isinstance(records,list):continue
        for record in records:
            if not isinstance(record,dict) or 'values' not in record:continue
            v=np.array(record['values']);m=v.mean();h=t.ppf(.975,4)*v.std(ddof=1)/np.sqrt(5)
            np.testing.assert_allclose([record['mean'],record['lower'],record['upper']],[m,m-h,m+h],rtol=1e-12,atol=1e-14)
            n+=1
    checks['paired_intervals_recomputed']=n
    for name in ['raw_rebuild_audit.json','training_replay_audit.json','existing_analysis_audit.json']:
        assert json.loads((a/name).read_text())['status']=='passed'
    readouts=json.loads((a/'zero_readouts/SUMMARY.json').read_text())
    assert len(readouts['records'])==45
    checks['readout_convergence_warnings']=sum(len(r['convergence_flags']) for r in readouts['records'])
    save(a/'FINAL_AUDIT.json',{'status':'passed','utc':now(),'checks':checks,
        'script_sha256':digest(__file__),'integrated_sha256':digest(a/'integrated/SUMMARY.json'),
        'scope':'Numerical, source, data separation and reproducibility checks; scientific interpretation requires separate review'})
    print(json.dumps(checks))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):main(guard(a.root))
