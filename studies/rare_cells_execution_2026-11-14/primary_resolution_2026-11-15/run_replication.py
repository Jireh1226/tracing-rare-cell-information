"""Fixed 40-seed CPU representation replication with unchanged GPU readouts.

No held-out outcome evaluation until every representation and readout is selected.
All writes stay in this new private study subdirectory.
"""
import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path('/work/rare-cell-study')
OUT = ROOT/'primary_resolution_2026-11-15'
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits
from build_raw_cache import save_json, sha256
from study_core import paired_draws, restored_weights
from train_ae import fit_ae
from readouts import fit_readouts

SEEDS = list(range(10000,10040))
CONDITIONS = ['high','low','weighted']
_CACHE = {}
_LIMITER = None


def initialize_worker():
    global _LIMITER
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _LIMITER = threadpool_limits(limits=1)


def prepare():
    assert Path.cwd().resolve()==ROOT and ROOT.stat().st_uid==os.getuid()
    assert not (OUT/'LOCK.json').exists()
    bridge = json.loads((OUT/'BRIDGE_RESULT.json').read_text())
    assert not bridge['passed']  # CPU fallback is the predeclared branch.
    selected = json.loads((ROOT/'results/width_selection_v1/SUMMARY.json').read_text())
    assert all(f['selected_widths'][0]==8 for f in selected['folds'])
    original_fits = json.loads((ROOT/'results/main_fits_v1/SUMMARY.json').read_text())
    original_readouts = json.loads((ROOT/'results/readouts_v1/SUMMARY.json').read_text())
    for filename,key in [('train_ae.py','fitter_sha256'),('study_core.py','core_sha256')]:
        assert sha256(ROOT/'scripts'/filename)==original_fits['lock'][key]
    assert sha256(ROOT/'scripts/readouts.py')==original_readouts['readout_code_sha256']
    paths = [ROOT/'docs/ANALYSIS_SPEC.md',ROOT/'configs/TRAINING_LOCK.json',
        ROOT/'results/width_selection_v1/SUMMARY.json', ROOT/'data/raw/hca_observations.csv.gz',
        OUT/'SPEC.md', OUT/'run_replication.py', OUT/'analyze_replication.py',
        OUT/'BRIDGE_RESULT.json', OUT/'original_audit/AUDIT.json',OUT/'audit_original.py',
        OUT/'COUNCIL.md', OUT/'test_replication.py', ROOT/'results/analysis_v1/RESULTS.json',
        ROOT/'results/main_fits_v1/SUMMARY.json',ROOT/'results/readouts_v1/SUMMARY.json']
    paths += [ROOT/'scripts'/name for name in ['train_ae.py','study_core.py','readouts.py',
        'evaluate_main.py','build_raw_cache.py','run_jarvis_python.sh']]
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    donors, labels = obs.donor_id.to_numpy(), obs.AuthorCellType.to_numpy()
    sample_hashes = {}
    receipts = []
    (OUT/'samples').mkdir(exist_ok=False)
    for fold in range(3):
        folder = ROOT/f'data/processed/fold_{fold}'
        paths += [folder/name for name in ['expression_log1p.npz','partitions.npz',
                    'manifest.json','training_reference_mean.npy','genes.csv']]
        parts = np.load(folder/'partitions.npz')
        forbidden = np.concatenate([parts[k] for k in ['probe','validation','test']])
        for seed in SEEDS:
            draws = paired_draws(parts['train'],donors,labels,20000,seed+1000*fold)
            low, high = draws['low'], draws['high']
            assert np.intersect1d(low,forbidden).size==np.intersect1d(high,forbidden).size==0
            assert (labels[low]=='cDC2').sum()==100 and (labels[high]=='cDC2').sum()==1000
            assert set(low[labels[low]=='cDC2'])<=set(high[labels[high]=='cDC2'])
            assert set(high[labels[high]!='cDC2'])<=set(low[labels[low]!='cDC2'])
            weights = restored_weights(labels[low]=='cDC2')
            np.testing.assert_allclose(weights.mean(),1,atol=1e-14)
            np.testing.assert_allclose(weights[labels[low]=='cDC2'].sum()/weights.sum(),.05,atol=1e-14)
            destination = OUT/f'samples/f{fold}_s{seed}.npz'
            np.savez_compressed(destination,low=low,high=high,weighted=low,weights=weights)
            sample_hashes[str(destination.relative_to(ROOT))]=sha256(destination)
            receipts.append(dict(fold=fold,seed=seed,sampling_seed=seed+1000*fold,
                train_cells=20000,low_target=100,high_target=1000,probe_overlap=0,
                heldout_overlap=0,weighted_target_mass=.05))
    lock = dict(utc=datetime.now(timezone.utc).isoformat(),seeds=SEEDS,folds=[0,1,2],
        conditions=CONDITIONS,width=8,device='cpu',workers=4,threads_per_worker=1,
        planned_fits=360,planned_readouts=240,
        hashes={str(p.relative_to(ROOT)):sha256(p) for p in paths},sample_hashes=sample_hashes,
        scope='Fresh seeds primary; original five planning only; no outcomes inspected before fixed count')
    save_json(OUT/'SAMPLE_AUDIT.json',dict(status='passed',receipts=receipts))
    save_json(OUT/'LOCK.json',lock)
    print(json.dumps({'prepared_samples':len(sample_hashes),'planned_fits':360,
                      'lock_sha256':sha256(OUT/'LOCK.json')}),flush=True)


def run_fit(task, lock_sha):
    global _CACHE
    fold, seed, condition = task
    assert not torch.cuda.is_available()
    if _CACHE.get('fold')!=fold:
        folder = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(folder/'expression_log1p.npz')
        parts = np.load(folder/'partitions.npz')
        _CACHE = dict(fold=fold,matrix=matrix,validation=matrix[parts['validation']].toarray())
    source = OUT/f'samples/f{fold}_s{seed}.npz'
    samples = np.load(source)
    run = OUT/f'fits/f{fold}_s{seed}_d8_{condition}_relu'
    if (run/'result.json').exists():
        config = json.loads((run/'config.json').read_text())
        assert config['metadata']['replication_lock']==lock_sha and config['device']=='cpu'
        result = json.loads((run/'result.json').read_text())
        assert result['selected_sha256']==sha256(run/'selected.npz')
    else:
        result = fit_ae(_CACHE['matrix'][samples[condition]].toarray(),_CACHE['validation'],
            8,seed,True,run,weights=samples['weights'] if condition=='weighted' else None,
            device='cpu',metadata=dict(phase='fresh original-primary replication',fold=fold,
                condition=condition,width_role='primary',sample_sha256=sha256(source),
                replication_lock=lock_sha))
    return dict(fold=fold,seed=seed,condition=condition,width=8,width_role='primary',model='relu',
                run=str(run.relative_to(ROOT)),**result)


def train():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
    assert Path.cwd().resolve()==ROOT
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    limiter = threadpool_limits(limits=1)
    lock = json.loads((OUT/'LOCK.json').read_text())
    for relative,digest in {**lock['hashes'],**lock['sample_hashes']}.items():
        assert sha256(ROOT/relative)==digest,relative
    assert lock['seeds']==SEEDS and lock['planned_fits']==360
    lock_sha = sha256(OUT/'LOCK.json')
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    target = (obs.AuthorCellType=='cDC2').to_numpy()
    related = obs.AuthorCellType.isin(['cDC2','Pre-cDC']).to_numpy()
    tasks = [(fold,seed,condition) for fold in range(3) for seed in SEEDS for condition in CONDITIONS]
    assert len(tasks)==len(set(tasks))==360
    fits, readouts = [], []
    started = time.monotonic()
    data_cache = {}
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize_worker) as pool:
        futures = {pool.submit(run_fit,task,lock_sha):task for task in tasks}
        for future in as_completed(futures):
            fit = future.result()
            fits.append(fit)
            if fit['condition'] in ['high','low']:
                fold = fit['fold']
                if fold not in data_cache:
                    d = ROOT/f'data/processed/fold_{fold}'
                    data_cache[fold] = (sparse.load_npz(d/'expression_log1p.npz'),np.load(d/'partitions.npz'))
                matrix,parts = data_cache[fold]
                source = ROOT/fit['run']/'selected.npz'
                assert sha256(source)==fit['selected_sha256']
                features = np.asarray(matrix@np.load(source)['W'].T,dtype=np.float32)
                folder = OUT/'readouts'/Path(fit['run']).name
                before = time.monotonic()
                fit_readouts(features,target,parts['probe'],parts['validation'],related,fit['seed'],folder)
                readouts.append(dict(source_run=fit['run'],readout_folder=str(folder.relative_to(ROOT)),
                    selected_representation_sha256=fit['selected_sha256'],
                    scores_sha256=sha256(folder/'scores.npz'),selection_sha256=sha256(folder/'selection.json'),
                    seconds=time.monotonic()-before))
            save_json(OUT/'progress.json',dict(completed_fits=len(fits),planned_fits=360,
                completed_readouts=len(readouts),planned_readouts=240,last_run=fit['run'],
                elapsed_seconds=time.monotonic()-started,scope='completion only; no heldout contrasts'))
            print(json.dumps(dict(completed_fits=len(fits),completed_readouts=len(readouts),
                                  last_run=fit['run'],elapsed=time.monotonic()-started)),flush=True)
    assert len(fits)==360 and len(readouts)==240
    for relative,digest in lock['hashes'].items():
        assert sha256(ROOT/relative)==digest,relative
    save_json(OUT/'FITS_DONE.json',dict(status='complete',fits=fits,readouts=readouts,
        lock_sha256=lock_sha,wall_seconds=time.monotonic()-started))
    subprocess.run([sys.executable,str(OUT/'analyze_replication.py')],cwd=ROOT,check=True)


def launch():
    assert Path.cwd().resolve()==ROOT and ROOT.stat().st_uid==os.getuid()
    assert (OUT/'LOCK.json').exists() and not (OUT/'LAUNCH.json').exists()
    os.umask(0o077)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='1')
    with (OUT/'replication.log').open('x') as log:
        process = subprocess.Popen(['bash',str(ROOT/'scripts/run_jarvis_python.sh'),
            str(OUT/'run_replication.py'),'train'],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt = dict(pid=process.pid,utc=datetime.now(timezone.utc).isoformat(),
        lock_sha256=sha256(OUT/'LOCK.json'),script_sha256=sha256(__file__),
        cpu_workers=4,threads_per_worker=1,gpu='GPU1 readouts only',scope=str(OUT))
    save_json(OUT/'LAUNCH.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','train','launch'])
    args = parser.parse_args()
    {'prepare':prepare,'train':train,'launch':launch}[args.action]()
