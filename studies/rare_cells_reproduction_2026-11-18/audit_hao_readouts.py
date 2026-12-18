"""Separate score/split audit. Does not import the training script."""
from pathlib import Path
from itertools import combinations
import hashlib
import json
import numpy as np
from scipy import sparse
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'output/hao'

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def ap(y, p):
    # Independent threshold-group implementation, including tied scores.
    order = np.argsort(-p, kind='stable')
    s, y = p[order], y[order]
    last = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s)-1]
    true = np.cumsum(y)[last]
    increments = np.diff(np.r_[0, true])
    return float(np.sum(increments * true/(last+1))/y.sum())

def nll(y, p):
    # sklearn clips using the original prediction dtype's machine epsilon.
    eps = np.finfo(p.dtype).eps
    q = np.clip(p, eps, 1-eps).astype(np.float64)
    return float(-np.mean(y*np.log(q)+(1-y)*np.log1p(-q)))

def summarize(rows):
    store = {}
    for row in rows:
        for donor, values in row['test'].items():
            for metric in ['AP', 'log_loss']:
                k = (row['representation'], row['family'], row['target'], metric, donor)
                store.setdefault(k, []).append(values[metric])
    donors = sorted({k[-1] for k in store})
    assert len(donors) == 8 and all(len(v) == 3 for v in store.values())
    means = {k: np.mean(v) for k, v in store.items()}
    output, differences = [], []
    rng = np.random.default_rng(20261118)
    resamples = rng.integers(0, 8, size=(5000, 8))
    for family in ['logistic', 'MLP']:
        for target in ['MAIT', 'gdT']:
            for metric in ['AP', 'log_loss']:
                for rep in ['expression', 'PCA20', 'PCA50']:
                    v = np.array([means[rep, family, target, metric, d] for d in donors])
                    output.append({'representation': rep, 'family': family, 'target': target,
                                   'metric': metric, 'donor_mean': float(v.mean()),
                                   'by_donor': dict(zip(donors, v.tolist()))})
                    if rep == 'expression':
                        continue
                    ref = np.array([means['expression', family, target, metric, d] for d in donors])
                    delta = v-ref
                    lo, hi = np.quantile(delta[resamples].mean(1), [.025, .975])
                    differences.append({'comparison': rep+' minus expression', 'family': family,
                        'target': target, 'metric': metric, 'difference': float(delta.mean()),
                        'paired_donor_bootstrap_95': [float(lo), float(hi)],
                        'material_accessibility_loss': bool(metric == 'AP' and delta.mean() < -.02 and hi < 0)})
    return {'means': output, 'contrasts': differences,
            'interval_scope': 'Exploratory paired donor bootstrap after averaging 3 seeds; eight donors; outer training folds overlap.'}

def main():
    meta = np.load(DATA/'metadata.npz')
    lookup = {c: i for i, c in enumerate(meta['cell_id'])}
    raw = sparse.load_npz(DATA/'raw_tcells.npz')
    logx = sparse.load_npz(DATA/'log_tcells.npz')
    gene_lookup = {g: i for i, g in enumerate(meta['gene_id'])}
    records, tests_seen, counts = [], [], {'splits': 0, 'predictions': 0, 'scores': 0, 'grid_boundaries': 0, 'model_replays': 0}
    for fold in range(4):
        out = DATA/f'readouts_fold{fold}'
        results = json.loads((out/'RESULTS.json').read_text())
        assert len(results) == 36
        lock = json.loads((out/'LOCK.json').read_text())
        assert lock['script_sha256'] == digest(ROOT/'run_hao_readouts.py')
        assert lock['protocol_sha256'] == digest(ROOT/'HAO_EXPERIMENT_PROTOCOL.md')
        for seed in range(3):
            split = np.load(out/f'split_seed{seed}.npz')
            groups = {k: set(split[k]) for k in ['representation_cells', 'classifier_cells',
                                              'validation_cells', 'test_cells']}
            for a, b in combinations(groups, 2):
                assert not groups[a] & groups[b], (fold, seed, a, b)
            rowids = {k: np.array([lookup[c] for c in split[k]]) for k in groups}
            ds = {k: set(meta['donor'][v]) for k, v in rowids.items()}
            assert not ds['test_cells'] & (ds['representation_cells'] | ds['classifier_cells'] | ds['validation_cells'])
            assert not ds['validation_cells'] & (ds['representation_cells'] | ds['classifier_cells'])
            assert len(rowids['classifier_cells']) == 500
            labels = meta['celltype.l2'][rowids['classifier_cells']]
            assert (labels == 'MAIT').sum() == (labels == 'gdT').sum() == 100
            detected = np.asarray((raw[rowids['representation_cells']] > 0).sum(0)).ravel() >= 3
            assert np.array_equal(meta['gene_id'][detected], split['genes'])
            if seed == 0:
                tests_seen.append(groups['test_cells'])
            counts['splits'] += 1
        for row in results:
            stem = f"{row['seed']}_{row['representation']}_{row['target']}_{row['family']}"
            data = np.load(out/f'predictions_{stem}.npz')
            split = np.load(out/f"split_seed{row['seed']}.npz")
            assert np.array_equal(data['cell_id'], split['test_cells'])
            ix = np.array([lookup[c] for c in data['cell_id']])
            assert np.array_equal(data['y'], (meta['celltype.l2'][ix] == row['target']).astype(int))
            assert np.array_equal(data['donor'], meta['donor'][ix])
            assert np.isfinite(data['p']).all() and ((data['p'] >= 0) & (data['p'] <= 1)).all()
            # Rebuild 64 predictions from stored model weights and preprocessing.
            gi = np.array([gene_lookup[g] for g in split['genes']])
            xx = logx[ix[:64]][:, gi].toarray()
            if row['representation'] != 'expression':
                pc = np.load(out/f"pca_seed{row['seed']}.npz")
                width = int(row['representation'][3:])
                xx = xx @ pc['components'].T - pc['mean'] @ pc['components'].T
                xx = xx[:, :width]
            scale = np.load(out/f"scale_{row['seed']}_{row['representation']}.npz")
            xx = xx[:, scale['variable']]
            # sklearn StandardScaler uses in-place float32 subtraction/division.
            xx -= scale['mean']
            xx /= scale['scale']
            if row['family'] == 'logistic':
                model = np.load(out/f'model_{stem}.npz')
                eta = (xx @ model['coef'].T + model['intercept']).ravel()
                replay = 1/(1+np.exp(-np.clip(eta, -700, 700)))
            else:
                model = nn.Sequential(nn.Linear(xx.shape[1], 64), nn.ReLU(), nn.Linear(64, 1))
                model.load_state_dict(torch.load(out/f'model_{stem}.pt', map_location='cpu', weights_only=True))
                with torch.no_grad():
                    replay = torch.sigmoid(model(torch.from_numpy(np.ascontiguousarray(xx)))).numpy().ravel()
            assert np.max(np.abs(replay-data['p'][:64])) < 2e-4, stem
            counts['model_replays'] += 1
            for donor, reported in row['test'].items():
                mask = data['donor'] == donor
                assert abs(ap(data['y'][mask], data['p'][mask])-reported['AP']) < 1e-10
                assert abs(nll(data['y'][mask], data['p'][mask])-reported['log_loss']) < 1e-6
                counts['scores'] += 2
            selection = json.loads((out/f'selection_{stem}.json').read_text())
            assert selection['validation_loss'] == row['validation_loss']
            counts['grid_boundaries'] += int(selection['boundary_after_extension'])
            trials = [t for t in selection['trials'] if t.get('converged', True)]
            assert abs(min(t['validation_loss'] for t in trials)-selection['validation_loss']) < 1e-12
            counts['predictions'] += 1
        records.extend(results)
    for a, b in combinations(tests_seen, 2):
        assert not a & b
    assert set.union(*tests_seen) == set(meta['cell_id'])
    summary = summarize(records)
    (DATA/'SUMMARY.json').write_text(json.dumps(summary, indent=2)+'\n')
    audit = {'status': 'passed', **counts, 'test_cells': len(meta['cell_id']),
             'checks': ['all cells tested once per seed', 'disjoint donors and cells',
                        'training-only gene filter', 'exact labels and predictions in [0,1]',
                        'independent AP and log-loss recalculation', 'validation-optimal selection',
                        'saved-weight and preprocessing prediction replay',
                        'protocol and source hashes unchanged'],
             'scope': 'Does not claim independent confirmation of the exploratory dataset choice.'}
    (DATA/'RESULT_AUDIT.json').write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps(audit, indent=2))
    print(json.dumps(summary['contrasts'], indent=2))

if __name__ == '__main__':
    main()
