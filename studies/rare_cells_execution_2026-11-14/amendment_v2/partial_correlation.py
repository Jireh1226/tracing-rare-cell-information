"""Prespecified imperfect-correlation boundary of the synthetic control."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common import digest, guard, now, save
from run_synthetic import measure, synthetic_data, restored_weights, fit_ae

HERE = Path(__file__).resolve().parent
LEVELS = [.25, .5, .75]


def permutation(n, seed, fraction):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    movable = order[int(round(n * fraction)):]
    index = np.arange(n)
    index[movable] = rng.permutation(movable)
    return index


def generated(seed, fraction):
    data = synthetic_data(seed)
    for split in ['low', 'high', 'validation', 'test']:
        x = data[split].copy()
        # Training pairs share the exact mapping. Validation/test use separate
        # mappings, without looking at amplitudes or activation labels.
        offset = {'low': 0, 'high': 0, 'validation': 10000, 'test': 20000}[split]
        for j in [1, 2]:
            index = permutation(len(x), 730000 + seed * 100 + j + offset, fraction)
            x[:, j] = x[index, 0]
        data[split] = x
    return data


def validate():
    for seed in range(5):
        base = synthetic_data(seed)
        for level in LEVELS:
            d = generated(seed, level)
            for split in ['low', 'high', 'validation', 'test']:
                np.testing.assert_array_equal(d[split][:, 0], base[split][:, 0])
                np.testing.assert_array_equal(d[split][:, 3:], base[split][:, 3:])
                for j in [1, 2]:
                    np.testing.assert_array_equal(np.sort(d[split][:, j]), np.sort(base[split][:, 0]))
    return {'marginals': True, 'unchanged_target_background': True, 'seeds': 5, 'levels': LEVELS}


def run(root):
    out = HERE / 'partial_correlation'
    out.mkdir(exist_ok=True)
    sources = {p.name: digest(p) for p in [Path(__file__), HERE / 'PARTIAL_CORRELATION_ADDENDUM.md',
        HERE / 'run_synthetic.py', HERE / 'common.py', root / 'scripts/study_core.py', root / 'scripts/train_ae.py']}
    lock = out / 'lock.json'
    if lock.exists():
        assert json.loads(lock.read_text())['sources'] == sources
    else:
        save(lock, {'utc': now(), 'sources': sources, 'planned_fits': 90, 'levels': LEVELS})
    checks = validate()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    records = []
    start = time.monotonic()
    with threadpool_limits(limits=1):
        for seed in range(5):
            for level in LEVELS:
                data = generated(seed, level)
                correlations = {s: np.corrcoef(data[s][:, :3].T).tolist() for s in ['low', 'high', 'validation', 'test']}
                for relu in [False, True]:
                    for condition in ['high', 'low', 'weighted']:
                        folder = out / 'fits' / f's{seed}_fraction{level:g}_{condition}_{"relu" if relu else "linear"}'
                        x = data['low' if condition == 'weighted' else condition]
                        weights = restored_weights(x[:, 0] > 0) if condition == 'weighted' else None
                        if (folder / 'result.json').exists():
                            result = json.loads((folder / 'result.json').read_text())
                        else:
                            result = fit_ae(x, data['validation'], 8, seed, relu, folder, weights=weights,
                                epochs=400, lr=.001, batch=512, device='cpu',
                                metadata={'fraction': level, 'condition': condition, 'lock_sha256': digest(lock)})
                        for checkpoint in ['selected', '400']:
                            p = folder / ('selected.npz' if checkpoint == 'selected' else 'checkpoint_0400.npz')
                            a = np.load(p)
                            metrics = measure(data['test'], a['W'], a['b'], relu)
                            assert np.isfinite(metrics['retention']).all()
                            records.append({'seed': seed, 'fraction': level, 'condition': condition,
                                'relu': relu, 'width': 8, 'checkpoint': checkpoint,
                                'best_epoch': result['best_epoch'], 'correlations': correlations, **metrics})
                        save(out / 'progress.json', {'utc': now(), 'completed': len(records)//2, 'planned': 90})
    save(out / 'SUMMARY.json', {'status': 'complete', 'utc': now(), 'records': records, 'fits': 90,
        'checks': checks, 'lock_sha256': digest(lock), 'seconds': time.monotonic()-start})


def launch(root):
    out = HERE / 'partial_correlation'
    out.mkdir(exist_ok=True)
    receipt = out / 'job.json'
    if receipt.exists():
        raise RuntimeError('Already launched')
    command = [sys.executable, str(Path(__file__)), '--root', str(root), 'run']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (out / 'run.log').open('x') as log:
        p = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
    save(receipt, {'utc': now(), 'pid': p.pid, 'command': command})
    print(json.dumps({'pid': p.pid, 'planned_fits': 90}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('stage', choices=['check', 'run', 'launch'])
    args = parser.parse_args()
    root = guard(args.root)
    if args.stage == 'check':
        print(json.dumps(validate()))
    else:
        {'run': run, 'launch': launch}[args.stage](root)
