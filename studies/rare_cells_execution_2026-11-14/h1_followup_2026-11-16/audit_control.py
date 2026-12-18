"""Independent raw-input audit of the frozen historical control screen."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda: stream.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def close(a, b, atol=1e-11, rtol=1e-8):
    if a is None or b is None:
        require(a is None and b is None, 'Definedness mismatch')
    else:
        np.testing.assert_allclose(a, b, atol=atol, rtol=rtol)


def quotas(n, capacity):
    # Integer quotient/remainder provides an independent allocation calculation.
    total = sum(capacity.values())
    require(0 <= n <= total, 'Insufficient stratum capacity')
    if n == 0:
        return {g: 0 for g in capacity}
    divisions = {g: divmod(n * capacity[g], total) for g in capacity}
    answer = {g: v[0] for g, v in divisions.items()}
    order = sorted(capacity, key=lambda g: (-divisions[g][1], g))
    for g in order[:n - sum(answer.values())]:
        answer[g] += 1
    return answer


def slope(y, z):
    if not np.isfinite(list(y) + list(z)).all():
        return float('nan')
    if all(v == z[0] for v in z):
        return 0.
    ym, zm = math.fsum(y) / len(y), math.fsum(z) / len(z)
    numerator = math.fsum((a - ym) * (b - zm) for a, b in zip(y, z))
    denominator = math.fsum((b - zm) ** 2 for b in z)
    return numerator / denominator if denominator else 0.


def sample_variance(values):
    if not np.isfinite(values).all():
        return float('nan')
    if all(v == values[0] for v in values):
        return 0.
    center = math.fsum(values) / len(values)
    return math.fsum((x - center) ** 2 for x in values) / (len(values) - 1)


def crossfit(y, z):
    betas, residuals = [], []
    for omitted in range(len(y)):
        indices = [j for j in range(len(y)) if j != omitted]
        beta = slope([y[j] for j in indices], [z[j] for j in indices])
        betas.append(beta)
        residuals.append(y[omitted] - beta * z[omitted])
    denominator = sample_variance(y)
    ratio = sample_variance(residuals) / denominator if denominator > 0 else None
    if not np.isfinite(betas + residuals).all() or (ratio is not None and not math.isfinite(ratio)):
        ratio = None
    return ratio, betas, residuals


def fixtures():
    require(quotas(2, {'a': 3, 'b': 3, 'c': 3}) == {'a': 1, 'b': 1, 'c': 0}, 'Quota tie')
    z = [-3., -1., 0., 2., 5.]
    r, b, values = crossfit([4 + 2 * v for v in z], z)
    close(b, [2.] * 5)
    close(values, [4.] * 5)
    require(r < 1e-25, 'Known linear fixture')
    for n in [38, 39, 40]:
        y = list(map(float, range(n)))
        require(crossfit(y, [.1] * n)[0] == 1, 'Constant control')
        require(crossfit([.1] * n, y)[0] is None, 'Constant outcome')
    return 'PASS'


def main(root):
    import pandas as pd
    from scipy import sparse
    out = root / 'h1_followup_2026-11-16'
    old = root / 'primary_resolution_2026-11-15'
    output_path = out / 'CONTROL_INDEPENDENT_AUDIT.json'
    require(not output_path.exists(), 'Audit output already exists')
    result = read(out / 'CONTROL_SCREEN_RESULTS.json')
    receipt = read(out / 'CONTROL_SCREEN_START.json')
    lock = read(old / 'LOCK.json')
    require(result['status'] == 'complete' and result['seed_units'] == 40 and result['new_fits'] == 0,
            'Incomplete or expanded screen')
    require(result['source_hashes'] == receipt['source_hashes'], 'Input receipt mismatch')
    hashes = result['source_hashes']
    required = ['data/raw/hca_observations.csv.gz', 'scripts/study_core.py',
                'primary_resolution_2026-11-15/analysis/RESULTS.json',
                'h1_followup_2026-11-16/CONTROL_SCREEN_SPEC.md',
                'h1_followup_2026-11-16/screen_control.py']
    for f in range(3):
        required += [f'data/processed/fold_{f}/{name}' for name in
                     ['expression_log1p.npz', 'partitions.npz', 'manifest.json']]
        required += [f'primary_resolution_2026-11-15/samples/f{f}_s{s}.npz' for s in range(10000, 10040)]
    require(set(required) <= set(hashes), 'Missing source provenance')
    for path, digest in hashes.items():
        require(sha(root / path) == digest, 'Changed input ' + path)
        if path in lock['hashes']:
            require(digest == lock['hashes'][path], 'Changed original input ' + path)
        if '/samples/' in path:
            require(digest == lock['sample_hashes'][path], 'Changed sample ' + path)
    require(sha(old / 'analysis/RESULTS.json') ==
            '424035c083b5677681dcaf4e01ae09439b24b4097d9c7b85a1e77d60c9847cd0', 'Changed original Y')
    obs = pd.read_csv(root / 'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    require(obs.index.is_unique, 'Duplicate metadata row ID')
    labels = list(zip(obs.donor_id.astype(str), obs.AuthorCellType.astype(str)))
    originals = {(x['fold'], x['seed'], x['condition']): x
                 for x in read(old / 'analysis/RESULTS.json')['records']}
    expected_keys = {(f, s) for f in range(3) for s in range(10000, 10040)}
    reported = {(x['fold'], x['seed']): x for x in result['rows']}
    require(len(result['rows']) == len(reported) == 120 and set(reported) == expected_keys,
            'Wrong fold/seed block set')
    account = {(x['fold'], x['donor'], x['label']): x for x in result['quota_accounting']}
    reconstructed, account_keys = {}, set()
    for f in range(3):
        folder = root / f'data/processed/fold_{f}'
        parts = np.load(folder / 'partitions.npz')
        train = parts['train']
        forbidden = set(np.concatenate([parts[k] for k in ['probe', 'validation', 'test']]))
        require(not set(train).intersection(forbidden) and len(set(train)) == len(train), 'Training leakage')
        panel = read(folder / 'manifest.json')['panel_local']['cDC2']
        require(len(set(panel)) == len(panel) == 20, 'Changed panel')
        matrix = sparse.load_npz(folder / 'expression_log1p.npz')
        require(matrix.shape == (len(obs), 2000), 'Metadata/matrix size mismatch')
        selected = matrix[train][:, panel].astype(np.float64)
        energy = np.asarray(selected.multiply(selected).sum(axis=1)).ravel() / 20
        require(np.isfinite(energy).all(), 'Nonfinite panel energy')
        h = dict(zip(map(int, train), map(float, energy)))
        groups = {}
        for row in train:
            groups.setdefault(labels[row], []).append(int(row))
        positive = {g: len(v) for g, v in groups.items() if g[1] == 'cDC2'}
        negative = {g: len(v) for g, v in groups.items() if g[1] != 'cDC2'}
        hp = quotas(1000, positive)
        lp = quotas(100, hp)
        ln = quotas(19900, negative)
        hn = quotas(19000, ln)
        q = {'low': lp | ln, 'high': hp | hn}
        means = {g: math.fsum(h[i] for i in members) / len(members) for g, members in groups.items()}
        expected = math.fsum((q['low'][g] - q['high'][g]) * means[g] for g in groups) / 20000
        for g, members in groups.items():
            key = (f, g[0], g[1]); account_keys.add(key)
            row = account[key]
            require(row['capacity'] == len(members) and row['low_quota'] == q['low'][g]
                    and row['high_quota'] == q['high'][g], 'Quota accounting mismatch')
            close(row['mean_h'], means[g])
        for s in range(10000, 10040):
            sample = np.load(old / f'samples/f{f}_s{s}.npz')
            raw, stable = {}, {}
            for arm in ['low', 'high']:
                ids = list(map(int, sample[arm]))
                require(len(ids) == len(set(ids)) == 20000 and set(ids).issubset(h), 'Invalid sample rows')
                require(not set(ids).intersection(forbidden), 'Sample leakage')
                counts = Counter(labels[i] for i in ids)
                require(all(counts[g] == q[arm][g] for g in groups), 'Sample quota mismatch')
                raw[arm] = math.fsum(h[i] for i in ids) / 20000
                stable[arm] = math.fsum(h[i] - means[labels[i]] for i in ids) / 20000
            z = stable['low'] - stable['high']
            direct = raw['low'] - raw['high'] - expected
            close(z, direct, rtol=1e-10)
            y = originals[f, s, 'low']['geometry']['A'] - originals[f, s, 'high']['geometry']['A']
            row = reported[f, s]
            close(row['Z'], z); close(row['direct_Z'], direct)
            close(row['exact_expected_raw_contrast'], expected); close(row['Y'], y, atol=1e-15)
            reconstructed[f, s] = (y, z)
    require(set(account) == account_keys and len(account) == len(result['quota_accounting']),
            'Extra/duplicate quota records')
    Y, Z = [], []
    seed_rows = {x['seed']: x for x in result['seed_rows']}
    require(len(seed_rows) == len(result['seed_rows']) == 40, 'Duplicate seed records')
    for s in range(10000, 10040):
        Y.append(math.fsum(reconstructed[f, s][0] for f in range(3)) / 3)
        Z.append(math.fsum(reconstructed[f, s][1] for f in range(3)) / 3)
        close(seed_rows[s]['Y'], Y[-1], atol=1e-15); close(seed_rows[s]['Z'], Z[-1])
    ratio, coefficients, adjusted = crossfit(Y, Z)
    deletions = []
    for omit in range(40):
        indices = [i for i in range(40) if i != omit]
        deletions.append(crossfit([Y[i] for i in indices], [Z[i] for i in indices])[0])
    evaluable = ratio is not None and all(v is not None for v in deletions)
    passed = bool(evaluable and ratio <= .5 and all(v < 1 for v in deletions))
    close(result['variance_ratio'], ratio)
    require(len(result['deleted_seed_ratios']) == 40 and len(result['loo_coefficients']) == 40,
            'Missing influence diagnostics')
    for computed, published in zip(deletions, result['deleted_seed_ratios']):
        close(computed, published)
    for computed, published in zip(coefficients, result['loo_coefficients']):
        close(computed if math.isfinite(computed) else None, published)
    close(result['original_SD'], math.sqrt(sample_variance(Y)))
    adjusted_sd = math.sqrt(sample_variance(adjusted))
    development_beta = slope(Y, Z)
    close(result['adjusted_SD'], adjusted_sd if math.isfinite(adjusted_sd) else None)
    close(result['all_development_coefficient'], development_beta if math.isfinite(development_beta) else None)
    require(result['gate_evaluable'] == evaluable and result['gate_passed'] == passed, 'Gate mismatch')
    require(all(sha(root / p) == digest for p, digest in hashes.items()), 'Inputs changed during audit')
    output = dict(status='PASS', scope='historical control screen only; no H1 inference',
                  variance_ratio=ratio, gate_passed=passed, gate_evaluable=evaluable,
                  blocks=120, seed_units=40, deleted_seed_ratios=deletions,
                  fixtures=fixtures(), results_sha256=sha(out / 'CONTROL_SCREEN_RESULTS.json'),
                  receipt_sha256=sha(out / 'CONTROL_SCREEN_START.json'), script_sha256=sha(Path(__file__)))
    with output_path.open('x') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
    print(json.dumps(output, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/work/rare-cell-study'))
    parser.add_argument('--test', action='store_true')
    args = parser.parse_args()
    if args.test:
        print(fixtures())
    else:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            main(args.root.resolve())
