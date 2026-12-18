"""Independent postcompletion audit; does not import pilot or geometry producers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

SEEDS = list(range(10000, 10008))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def geometry(path, panel):
    W = np.asarray(np.load(path)['W'], dtype=np.float64)
    check(W.ndim == 2 and W.shape[0] == 8 and np.isfinite(W).all(), 'Invalid W')
    gram = W.T @ W
    numerator = np.diag(gram) ** 2
    denominator = np.square(gram).sum(axis=0)
    D = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    check(np.isfinite(D).all() and (D >= 0).all() and (D <= 1 + 1e-12).all(), 'Invalid D')
    return float(D[panel].mean())


def variance_ratio(new, old):
    # Independent arithmetic rather than importing producer ratio().
    old = np.asarray(old, dtype=float)
    new = np.asarray(new, dtype=float)
    if not np.isfinite(old).all() or not np.isfinite(new).all() or np.all(old == old[0]):
        return None
    denominator = sum((old - sum(old) / len(old)) ** 2)
    numerator = sum((new - sum(new) / len(new)) ** 2)
    if not np.isfinite(denominator) or denominator <= 0:
        return None
    value = float(numerator / denominator)
    return value if np.isfinite(value) else None


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-13)


def main(root):
    out = root / 'h1_followup_2026-11-16'
    old = root / 'primary_resolution_2026-11-15'
    lock = read(out / 'PILOT_LOCK.json')
    oldlock = read(old / 'LOCK.json')
    receipt = read(out / 'PILOT_FITS_DONE.json')
    expected = {(f, s) for f in range(3) for s in SEEDS}
    fits = receipt['fits']
    check(receipt['status'] == 'complete' and len(fits) == 24, 'Incomplete receipt')
    check({(x['fold'], x['seed']) for x in fits} == expected, 'Duplicate/missing fit block')
    check(lock['seeds'] == SEEDS and lock['folds'] == [0, 1, 2], 'Changed blocks')
    check(lock['new_fits'] == 24 and lock['device'] == 'cpu' and lock['workers'] == 4,
          'Changed resource envelope')
    for path, digest in lock['hashes'].items():
        check(sha(root / path) == digest, f'Changed locked file: {path}')
    for fold in range(3):
        for name in ['expression_log1p.npz', 'partitions.npz', 'manifest.json']:
            relative = f'data/processed/fold_{fold}/{name}'
            check(sha(root / relative) == oldlock['hashes'][relative], 'Changed original data')
    for name in ['study_core.py', 'train_ae.py', 'build_raw_cache.py', 'run_jarvis_python.sh']:
        relative = f'scripts/{name}'
        check(sha(root / relative) == oldlock['hashes'][relative], 'Changed original source')
    original = {(r['fold'], r['seed'], r['condition']): r
                for r in read(old / 'analysis/RESULTS.json')['records']}
    original_fits = {(r['fold'], r['seed'], r['condition']): r
                     for r in read(old / 'FITS_DONE.json')['fits']}
    rows, times = [], []
    for fit in sorted(fits, key=lambda x: (x['fold'], x['seed'])):
        fold, seed = fit['fold'], fit['seed']
        run = root / fit['run']
        check(run == out / f'pilot_fits/f{fold}_s{seed}_aligned_low', 'Unexpected run path')
        data = root / f'data/processed/fold_{fold}'
        panel = read(data / 'manifest.json')['panel_local']['cDC2']
        check(len(panel) == len(set(panel)) == 20, 'Changed marker panel')
        parts = np.load(data / 'partitions.npz')
        source = old / f'samples/f{fold}_s{seed}.npz'
        check(sha(source) == oldlock['sample_hashes'][str(source.relative_to(root))],
              'Changed original samples')
        baseline_sample = np.load(source)
        source_new = out / f'pilot_samples/f{fold}_s{seed}.npz'
        sample = np.load(source_new)
        low, high, mapped = sample['old_low'], sample['high'], sample['aligned_low']
        np.testing.assert_array_equal(low, baseline_sample['low'])
        np.testing.assert_array_equal(high, baseline_sample['high'])
        check(len(low) == len(high) == len(mapped) == 20000, 'Changed sample size')
        check(len(set(low)) == len(set(high)) == 20000, 'Duplicate sampled cell')
        # Independently express mapping with dictionaries/sets, not intersect1d indices.
        shared = set(low).intersection(high)
        missing = iter(sorted(set(low).difference(high)))
        reference = np.array([row if row in shared else next(missing) for row in high])
        np.testing.assert_array_equal(mapped, reference)
        check(len(shared) == 19100 and sum(mapped == high) == 19100, 'Alignment failure')
        np.testing.assert_array_equal(np.sort(mapped), np.sort(low))
        forbidden = set(np.concatenate([parts[k] for k in ['probe', 'validation', 'test']]))
        check(not set(mapped).intersection(forbidden) and not set(high).intersection(forbidden),
              'Held-out leakage')
        check(set(mapped).issubset(parts['train']) and set(high).issubset(parts['train']),
              'Nontraining rows')
        config = read(run / 'config.json')
        result = read(run / 'result.json')
        check(sha(run / 'config.json') == result['config_sha256'] == fit['config_sha256'],
              'Config receipt mismatch')
        check(sha(run / 'selected.npz') == result['selected_sha256'] == fit['selected_sha256'],
              'Selected model receipt mismatch')
        for key, value in dict(width=8, seed=seed, relu=True, epochs=400, lr=.001,
                               batch=512, device='cpu').items():
            check(config[key] == value, f'Changed training setting: {key}')
        check(config['metadata']['sample_sha256'] == sha(source_new), 'Sample metadata mismatch')
        check(config['metadata']['pilot_lock_sha256'] == sha(out / 'PILOT_LOCK.json'),
              'Lock metadata mismatch')
        for name in ['study_core.py', 'train_ae.py']:
            check(config['source_hashes'][name] == sha(root / 'scripts' / name), 'Fit source mismatch')
        history = [json.loads(line) for line in (run / 'history.jsonl').read_text().splitlines()]
        check([h['epoch'] for h in history] == list(range(401)), 'Incomplete history')
        losses = [h['validation_mse'] for h in history]
        check(np.isfinite(losses).all() and np.isfinite([h['train_mse'] for h in history]).all(),
              'Nonfinite history')
        selected = min(range(401), key=lambda epoch: losses[epoch])
        check(result['best_epoch'] == fit['best_epoch'] == selected, 'Wrong earliest-best epoch')
        close(result['best_validation_mse'], losses[selected])
        close(result['selected_train_mse'], history[selected]['train_mse'])
        close(result['final_validation_mse'], losses[-1])
        check(result['steps'] == 400 * 40, 'Wrong optimizer step count')
        if (run / f'checkpoint_{selected:04d}.npz').exists():
            selected_arrays = np.load(run / 'selected.npz')
            saved_arrays = np.load(run / f'checkpoint_{selected:04d}.npz')
            for key in ['W', 'b']:
                np.testing.assert_array_equal(selected_arrays[key], saved_arrays[key])
        initial = np.load(run / 'checkpoint_0000.npz')
        values = {'aligned_low': geometry(run / 'selected.npz', panel)}
        runtime = dict(fold=fold, seed=seed, aligned_low_seconds=result['seconds'])
        for condition in ['high', 'low']:
            oldfit = original_fits[fold, seed, condition]
            baseline = root / oldfit['run']
            check(sha(baseline / 'selected.npz') == oldfit['selected_sha256'], 'Changed baseline W')
            old_initial = np.load(baseline / 'checkpoint_0000.npz')
            for key in ['W', 'b']:
                np.testing.assert_array_equal(initial[key], old_initial[key])
            values[condition] = geometry(baseline / 'selected.npz', panel)
            close(values[condition], original[fold, seed, condition]['geometry']['A'])
            runtime[condition + '_seconds'] = read(baseline / 'result.json')['seconds']
        rows.append(dict(fold=fold, seed=seed, **values))
        times.append(runtime)
    B, C = [], []
    for seed in SEEDS:
        block = [r for r in rows if r['seed'] == seed]
        B.append(sum(r['low'] - r['high'] for r in block) / 3)
        C.append(sum(r['aligned_low'] - r['high'] for r in block) / 3)
    B, C = np.array(B), np.array(C)
    r = variance_ratio(C, B)
    loo = [variance_ratio(np.delete(C, j), np.delete(B, j)) for j in range(8)]
    evaluable = r is not None and all(x is not None for x in loo)
    passed = bool(evaluable and r <= .5 and all(x < 1 for x in loo))
    rng = np.random.default_rng(20261116)
    boot = []
    for _ in range(10000):
        idx = rng.integers(0, 8, 8)
        value = variance_ratio(C[idx], B[idx])
        if value is not None:
            boot.append(value)
    interval = np.percentile(boot, [2.5, 97.5]).tolist() if len(boot) >= 9900 else None
    producer = read(out / 'PILOT_RESULTS.json')
    close(B, producer['old_contrasts'])
    close(C, producer['aligned_contrasts'])
    for computed, published in [(r, producer['variance_ratio']),
                                (interval, producer['descriptive_bootstrap_ratio_interval'])]:
        if computed is None:
            check(published is None, 'Undefined value mismatch')
        else:
            close(computed, published)
    for computed, published in zip(loo, producer['leave_one_out_ratios']):
        check((computed is None) == (published is None), 'LOO definedness mismatch')
        if computed is not None:
            close(computed, published)
    check(producer['gate_passed'] == passed and producer['gate_evaluable'] == evaluable, 'Gate mismatch')
    check(producer['valid_bootstraps'] == len(boot) and
          producer['degenerate_bootstraps'] == 10000 - len(boot), 'Bootstrap count mismatch')
    new_seconds = sum(t['aligned_low_seconds'] for t in times)
    low_seconds = sum(t['low_seconds'] for t in times)
    high_seconds = sum(t['high_seconds'] for t in times)
    close(producer['total_new_fit_cpu_seconds'], new_seconds)
    close(producer['baseline_low_fit_seconds'], low_seconds)
    close(producer['baseline_high_fit_seconds'], high_seconds)
    close(producer['estimated_two_fit_production_cost_ratio'],
          (new_seconds + high_seconds) / (low_seconds + high_seconds))
    for path, digest in lock['hashes'].items():
        check(sha(root / path) == digest, 'Input changed during audit')
    output = dict(status='PASS',fits=24,independent_geometry='explicit full W.T @ W',
                  variance_ratio=r,leave_one_out_ratios=loo,gate_passed=passed,
                  gate_evaluable=evaluable,descriptive_bootstrap_ratio_interval=interval,
                  valid_bootstraps=len(boot),degenerate_bootstraps=10000-len(boot),
                  times=times,lock_sha256=sha(out / 'PILOT_LOCK.json'),
                  results_sha256=sha(out / 'PILOT_RESULTS.json'),script_sha256=sha(Path(__file__)))
    with (out / 'PILOT_INDEPENDENT_AUDIT.json').open('x') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
    print(json.dumps({k:v for k,v in output.items() if k != 'times'}, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/work/rare-cell-study'))
    with threadpool_limits(limits=1):
        main(parser.parse_args().root.resolve())
