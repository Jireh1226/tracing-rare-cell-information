"""Prepare and run the fixed 45-fit zero-target control; no historical PIDs."""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from common import digest, guard, now, save, zero_replacement

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE.parent))  # local checkout also has flat original sources
from train_ae import fit_ae

_CACHE = {}
_LIMIT = None


def source_lock(root):
    scripts = root / 'scripts'
    paths = [HERE / n for n in ['SPEC.md', 'common.py', 'run_zero.py', 'test_amendment.py']]
    paths += [scripts / n for n in ['train_ae.py', 'study_core.py', 'build_raw_cache.py']]
    paths += [root / 'configs/TRAINING_LOCK.json', root / 'results/main_fits_v1/SUMMARY.json']
    return {str(p.relative_to(root)): digest(p) for p in paths}


def prepare(root):
    out = root / 'amendment_v2/zero'
    lockpath = out / 'lock.json'
    if lockpath.exists():
        lock = json.loads(lockpath.read_text())
        assert lock['sources'] == source_lock(root), 'Source changed after preparation'
        for r in lock['samples']:
            assert digest(root / r['path']) == r['sha256']
        return lock
    out.mkdir(parents=True, exist_ok=True)
    obs = pd.read_csv(root / 'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    labels, donors = obs.AuthorCellType.to_numpy(), obs.donor_id.to_numpy()
    records = []
    for fold in range(3):
        folder = root / f'data/processed/fold_{fold}'
        parts = np.load(folder / 'partitions.npz')
        for seed in range(5):
            original = folder / f'samples_seed_{seed}.npz'
            low = np.load(original)['low']
            zero, added = zero_replacement(low, parts['train'], labels, donors, 210000+1000*fold+seed)
            assert len(zero) == 20000 and len(added) == 100
            for excluded in ['probe', 'validation', 'test']:
                assert np.intersect1d(zero, parts[excluded]).size == 0
            path = out / f'f{fold}_s{seed}_samples.npz'
            if path.exists():
                raise RuntimeError(f'Partial preparation retained: {path}')
            np.savez_compressed(path, zero=zero, replacement=added, original_low=low)
            records.append({'fold': fold, 'seed': seed, 'path': path.relative_to(root),
                'sha256': digest(path), 'original_sample_sha256': digest(original),
                'rows': len(zero), 'target_rows': 0, 'replacement_rows': len(added),
                'optimizer_steps': 400*int(np.ceil(len(zero)/512)),
                'replacement_ids': obs.index[added].tolist()})
    lock = {'created_utc': now(), 'sources': source_lock(root), 'samples': records,
            'planned_fits': 45, 'max_workers': 4, 'device': 'cpu',
            'scope': 'AE training exposure only; preprocessing and classifier labels unchanged'}
    save(lockpath, lock)
    return lock


def initialize():
    global _LIMIT
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _LIMIT = threadpool_limits(limits=1)


def worker(rootstr, task, lockhash):
    global _CACHE
    root = guard(rootstr)
    fold, seed, width, relu = task
    folder = root / f'data/processed/fold_{fold}'
    if _CACHE.get('fold') != fold:
        matrix = sparse.load_npz(folder / 'expression_log1p.npz')
        parts = np.load(folder / 'partitions.npz')
        _CACHE = {'fold': fold, 'x': matrix, 'validation': matrix[parts['validation']].toarray()}
    sample = root / f'amendment_v2/zero/f{fold}_s{seed}_samples.npz'
    rows = np.load(sample)['zero']
    kind = 'relu' if relu else 'linear'
    run = root / f'amendment_v2/zero/fits/f{fold}_s{seed}_d{width}_zero_{kind}'
    resultpath = run / 'result.json'
    if resultpath.exists():
        result = json.loads(resultpath.read_text())
        cfg = json.loads((run / 'config.json').read_text())
        assert cfg['metadata']['amendment_lock'] == lockhash
        assert digest(run / 'selected.npz') == result['selected_sha256']
    else:
        result = fit_ae(_CACHE['x'][rows].toarray(), _CACHE['validation'], width, seed,
            relu, run, epochs=400, lr=.001, batch=512, device='cpu',
            metadata={'fold': fold, 'condition': 'zero', 'amendment_lock': lockhash,
                      'sample_sha256': digest(sample), 'phase': 'zero-target validity control'})
    return {'fold': fold, 'seed': seed, 'width': width, 'model': kind,
            'condition': 'zero', 'run': str(run.relative_to(root)), **result}


def run(root):
    lock = prepare(root)
    out = root / 'amendment_v2/zero'
    tasks = [(f,s,d,r) for f in range(3) for s in range(5)
             for d,r in [(8,True),(8,False),(128,True)]]
    lockhash = digest(out / 'lock.json')
    start = time.monotonic()
    records = {}
    with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize) as pool:
        futures = {pool.submit(worker,str(root),t,lockhash):t for t in tasks}
        for future in as_completed(futures):
            result = future.result()
            records[futures[future]] = result
            save(out / 'progress.json', {'utc': now(), 'completed': len(records), 'planned': len(tasks),
                'wall_seconds': time.monotonic()-start, 'last': result})
            print(json.dumps({'completed': len(records), 'run': result['run']}), flush=True)
    save(out / 'SUMMARY.json', {'status': 'complete', 'lock_sha256': lockhash,
        'fits': [records[t] for t in tasks], 'wall_seconds': time.monotonic()-start})


def launch(root):
    prepare(root)
    out = root / 'amendment_v2/zero'
    receipt = out / 'job.json'
    if receipt.exists():
        raise RuntimeError('Launch already recorded; inspect progress instead of duplicating it')
    command = [str(root / '.venv/bin/python'), str(HERE / 'run_zero.py'), '--root', str(root), 'fit']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with (out / 'run.log').open('x') as log:
        process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record = {'pid': process.pid, 'utc': now(), 'command': command, 'device': 'CPU', 'owner_uid': os.getuid()}
    save(receipt, record)
    print(json.dumps(record))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('stage', choices=['prepare','fit','launch'])
    args = parser.parse_args()
    root = guard(args.root)
    {'prepare': prepare, 'fit': run, 'launch': launch}[args.stage](root)
