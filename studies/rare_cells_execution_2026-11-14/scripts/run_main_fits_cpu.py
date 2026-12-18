"""The approved 135-fit grid on four one-thread CPU workers.

Uses the unchanged train_ae fitter and study_core. No held-out evaluation.
"""
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from build_raw_cache import ROOT, save_json, sha256
from study_core import weighted_pca
from train_ae import fit_ae


_CACHE = {}
_LIMITER = None


def initialize_worker():
    global _LIMITER
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    _LIMITER = threadpool_limits(limits=1)


def descriptors(selections, seeds):
    tasks = []
    for fold in range(3):
        widths = selections['folds'][fold]['selected_widths']
        assert len(widths) == 2 and widths[0] != widths[1]
        for seed in seeds:
            for condition in ['high', 'low', 'weighted']:
                for wi, width in enumerate(widths):
                    for relu in ([True, False] if wi == 0 else [True]):
                        tasks.append((fold, seed, condition, wi, width, relu))
    return tasks


def run_fit(task, config, main_spec):
    global _CACHE
    fold, seed, condition, wi, width, relu = task
    assert Path.cwd().resolve() == ROOT and not torch.cuda.is_available()
    if _CACHE.get('fold') != fold:
        folder = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(folder/'expression_log1p.npz')
        parts = np.load(folder/'partitions.npz')
        _CACHE = {'fold': fold, 'matrix': matrix,
                  'validation': matrix[parts['validation']].toarray()}
    sample_path = ROOT/f'data/processed/fold_{fold}/samples_seed_{seed}.npz'
    samples = np.load(sample_path)
    train = _CACHE['matrix'][samples[condition]].toarray()
    weights = samples['weights'] if condition == 'weighted' else None
    kind = 'relu' if relu else 'linear'
    run = ROOT/f'results/main_fits_v1/f{fold}_s{seed}_d{width}_{condition}_{kind}'
    if (run/'result.json').exists():
        result = json.loads((run/'result.json').read_text())
        saved = json.loads((run/'config.json').read_text())
        assert saved['metadata']['main_lock'] == main_spec and saved['device'] == 'cpu'
    else:
        result = fit_ae(train, _CACHE['validation'], width, seed, relu, run,
            weights=weights, epochs=config['epochs'], lr=config['learning_rate'],
            batch=config['batch_size'], device='cpu',
            metadata={'phase': 'main biological fit; test not evaluated',
                'fold': fold, 'condition': condition,
                'width_role': 'primary' if wi == 0 else 'sensitivity',
                'sample_sha256': sha256(sample_path), 'main_lock': main_spec})
    record = {'fold': fold, 'seed': seed, 'width': width,
        'width_role': 'primary' if wi == 0 else 'sensitivity', 'condition': condition,
        'model': kind, 'run': str(run.relative_to(ROOT)), **result}
    if not relu:
        pca_path = run/'pca_check.json'
        if not pca_path.exists():
            start = time.monotonic()
            wp = np.ones(len(train)) if weights is None else weights
            mean = np.average(train.astype(np.float64), axis=0, weights=wp)
            Wplus, _, eigenvalues, lossplus = weighted_pca(train, width+1, wp)
            W = Wplus[:width].copy()
            b = mean-(mean@W.T)@W
            optimum = lossplus+eigenvalues[-1]/train.shape[1]
            mean_error = float(np.average(((train-mean)**2).mean(1), weights=wp))
            pca = {'train_mse': optimum, 'mean_train_mse': mean_error,
                'eigenvalues_including_next': eigenvalues.tolist(),
                'cutoff_eigengap': float(eigenvalues[-2]-eigenvalues[-1]),
                'final_relative_excess': (result['final_train_mse']-optimum)/(mean_error-optimum),
                'selected_relative_excess': (result['selected_train_mse']-optimum)/(mean_error-optimum),
                'seconds': time.monotonic()-start}
            pca['optimization_warning'] = pca['final_relative_excess'] > .05
            np.savez_compressed(run/'pca_reference.npz', W=W, b=b, eigenvalues=eigenvalues)
            save_json(pca_path, pca)
        record['pca_check'] = json.loads(pca_path.read_text())
    return record


def main():
    assert Path.cwd().resolve() == ROOT and not torch.cuda.is_available()
    selection_path = ROOT/'results/width_selection_v1/SUMMARY.json'
    selections = json.loads(selection_path.read_text())
    assert selections['status'] == 'passed'
    config_path = ROOT/'configs/TRAINING_LOCK.json'
    config = json.loads(config_path.read_text())
    assert selections['training_lock_sha256'] == sha256(config_path)
    out = ROOT/'results/main_fits_v1'
    out.mkdir(exist_ok=True)
    main_spec = {'training_lock_sha256': sha256(config_path),
        'analysis_spec_sha256': sha256(ROOT/'docs/ANALYSIS_SPEC.md'),
        'width_selection_sha256': sha256(selection_path),
        'fitter_sha256': sha256(ROOT/'scripts/train_ae.py'),
        'core_sha256': sha256(ROOT/'scripts/study_core.py'),
        'driver_sha256': sha256(Path(__file__)), 'device': 'cpu',
        'maximum_workers': 4, 'threads_per_worker': 1,
        'execution_amendment_sha256': sha256(ROOT/'docs/CPU_EXECUTION_AMENDMENT.md')}
    if (out/'lock.json').exists():
        assert json.loads((out/'lock.json').read_text()) == main_spec
    else:
        save_json(out/'lock.json', main_spec)
    tasks = descriptors(selections, config['main_seeds'])
    assert len(tasks) == len(set(tasks)) == 135
    started = time.monotonic()
    records = {}
    with ProcessPoolExecutor(max_workers=4,
            mp_context=multiprocessing.get_context('spawn'), initializer=initialize_worker) as pool:
        futures = {pool.submit(run_fit, task, config, main_spec): task for task in tasks}
        for future in as_completed(futures):
            record = future.result()
            records[futures[future]] = record
            save_json(out/'progress.json', {'completed': len(records), 'planned': 135,
                'last': record, 'wall_seconds': time.monotonic()-started, 'device': 'cpu',
                'maximum_workers': 4, 'threads_per_worker': 1})
            print(json.dumps({'completed': len(records), 'planned': 135,
                'run': record['run'], 'seconds': record['seconds']}), flush=True)
    save_json(out/'SUMMARY.json', {'status': 'complete', 'fits': [records[t] for t in tasks],
        'lock': main_spec, 'wall_seconds': time.monotonic()-started,
        'scope': 'CPU fitting only; main held-out analysis follows without retuning'})


if __name__ == '__main__':
    main()
