"""Exploratory selected/400 geometry accounting on completed saved models only."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits

ROOT = Path('/work/rare-cell-study')
BASE = ROOT / 'primary_resolution_2026-11-15'
DEST = BASE / 'geometry_reconciliation'
LOCK_SHA = 'a5158777364f51a5991aa8578dbfcdf99b2abe250ce6cfeafecf7a864d29fcd7'
RESULT_SHA = '424035c083b5677681dcaf4e01ae09439b24b4097d9c7b85a1e77d60c9847cd0'
sys.path.insert(0, str(ROOT / 'mechanism_v5'))
from readout_geometry import factorize, split_change

METRICS = ['D_change', 'leverage_change', 'spectral_factor_change',
           'allocation_component', 'spectral_component']


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def interval(values):
    values = np.asarray(values, float)
    assert len(values) > 1 and np.isfinite(values).all()
    sd = values.std(ddof=1)
    half = t.ppf(.975, len(values)-1) * sd / np.sqrt(len(values))
    mean = values.mean()
    return dict(n=len(values), mean=float(mean), sd=float(sd),
                lower=float(mean-half), upper=float(mean+half))


def checked_geometry(W):
    W = np.asarray(W, float)
    assert W.ndim == 2 and np.isfinite(W).all()
    result = factorize(W)
    D, p, r = (result[key] for key in ['D', 'leverage', 'spectral_factor'])
    rank = len(result['singular_values'])
    np.testing.assert_allclose(D, p*r, atol=1e-12, rtol=1e-9)
    np.testing.assert_allclose(p.sum(), rank, atol=1e-9, rtol=1e-9)
    assert np.isfinite(D).all() and np.isfinite(p).all() and np.isfinite(r).all()
    assert (D >= 0).all() and (p >= 0).all() and (r >= 0).all()
    assert (D <= p+1e-10).all() and (p <= 1+1e-10).all() and (r <= 1+1e-10).all()
    return result


def contrasts(levels):
    rows = []
    keys = ['checkpoint', 'fold', 'seed', 'marker_index', 'gene_id', 'symbol']
    for identity, group in levels.groupby(keys, sort=True):
        by_condition = group.set_index('condition')
        assert set(by_condition.index) == {'high', 'low', 'weighted'} and len(group) == 3
        for endpoint, a, b in [('H1', 'low', 'high'), ('H2', 'weighted', 'low')]:
            first, second = by_condition.loc[b], by_condition.loc[a]
            allocation, spectral = split_change(first.leverage, first.spectral_factor,
                                                 second.leverage, second.spectral_factor)
            delta = second.D-first.D
            np.testing.assert_allclose(allocation+spectral, delta, atol=1e-12, rtol=1e-9)
            rows.append(dict(zip(keys, identity)) | dict(endpoint=endpoint,
                D_change=float(delta), leverage_change=float(second.leverage-first.leverage),
                spectral_factor_change=float(second.spectral_factor-first.spectral_factor),
                allocation_component=float(allocation), spectral_component=float(spectral),
                zero_leverage_endpoint=bool(first.leverage == 0 or second.leverage == 0),
                cross_zero_leverage=bool((first.leverage == 0) != (second.leverage == 0))))
    return pd.DataFrame(rows)


def seed_average(table, keys, metrics):
    groups = table.groupby(keys + ['seed', 'fold'], as_index=False)[metrics].mean()
    counts = table.groupby(keys + ['seed', 'fold']).size()
    assert (counts == 20).all()
    assert (groups.groupby(keys + ['seed']).size() == 3).all()
    return groups.groupby(keys + ['seed'], as_index=False)[metrics].mean(), groups


def summaries(table, keys, metrics):
    result = []
    for identity, group in table.groupby(keys, sort=True):
        identity = identity if isinstance(identity, tuple) else (identity,)
        assert sorted(group.seed) == list(range(10000, 10040))
        for metric in metrics:
            result.append(dict(zip(keys, identity)) | dict(metric=metric) | interval(group[metric]))
    return result


def run():
    assert Path.cwd().resolve() == ROOT and Path(__file__).resolve().parent == BASE
    assert sha(BASE/'LOCK.json') == LOCK_SHA
    assert sha(BASE/'analysis/RESULTS.json') == RESULT_SHA
    done = json.loads((BASE/'DONE.json').read_text())
    fits = json.loads((BASE/'FITS_DONE.json').read_text())
    audit = json.loads((BASE/'AUDIT_EXECUTION.json').read_text())
    assert done['status'] == fits['status'] == 'complete' and audit['status'] == 'PASS'
    assert done['results_sha256'] == RESULT_SHA and fits['lock_sha256'] == LOCK_SHA
    expected = {(f, s, c) for f in range(3) for s in range(10000, 10040)
                for c in ['high', 'low', 'weighted']}
    assert len(fits['fits']) == 360
    assert {(f['fold'], f['seed'], f['condition']) for f in fits['fits']} == expected
    assert len(fits['readouts']) == 240
    prior_audit = json.loads((BASE/'INDEPENDENT_AUDIT.json').read_text())
    assert prior_audit['status'] == 'PASS'
    inventory = {}
    for fit in fits['fits']:
        names = [f'checkpoint_{e:04d}.npz' for e in [0, 25, 50, 100, 200, 400]]
        names += ['selected.npz', 'history.jsonl', 'config.json', 'result.json']
        for name in names:
            path = ROOT/fit['run']/name
            inventory[str(path.relative_to(ROOT))] = sha(path)
    for readout in fits['readouts']:
        for name in ['scores.npz', 'selection.json', 'scaler.npz', 'linear.npz', 'mlp.npz']:
            path = ROOT/readout['readout_folder']/name
            inventory[str(path.relative_to(ROOT))] = sha(path)
    inventory_digest = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    assert len(inventory) == prior_audit['artifact_hashes_checked'] == 4800
    assert inventory_digest == prior_audit['artifact_manifest_digest']
    DEST.mkdir(exist_ok=True)
    if (DEST/'START.json').exists():
        raise RuntimeError('Preserve the prior attempt; do not overwrite or repeat it')
    source_paths = [BASE/'GEOMETRY_RECONCILIATION_SPEC.md', Path(__file__),
                   Path(factorize.__code__.co_filename), BASE/'LOCK.json',
                   BASE/'FITS_DONE.json', BASE/'DONE.json', BASE/'AUDIT_EXECUTION.json',
                   BASE/'analysis/RESULTS.json', BASE/'analysis/fresh_seed_contrasts.csv',
                   BASE/'INDEPENDENT_AUDIT.json']
    for fold in range(3):
        source_paths += [ROOT/f'data/processed/fold_{fold}'/name
                         for name in ['manifest.json', 'genes.csv']]
    for fit in fits['fits']:
        source = ROOT/fit['run']/'selected.npz'
        assert sha(source) == fit['selected_sha256']
        source_paths += [source, ROOT/fit['run']/'checkpoint_0400.npz']
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in source_paths}
    save(DEST/'START.json', dict(utc=datetime.now(timezone.utc).isoformat(), input_hashes=hashes,
         fit_count=360, model_checkpoint_records=720, new_fits=0, fresh_primary_outcomes_already_seen=True))
    levels, models = [], []
    exact_400_controls = 0
    metadata = {}
    for fold in range(3):
        folder = ROOT/f'data/processed/fold_{fold}'
        panel = np.array(json.loads((folder/'manifest.json').read_text())['panel_local']['cDC2'])
        genes = pd.read_csv(folder/'genes.csv', index_col=0)
        assert len(panel) == 20 and len(set(panel)) == 20
        metadata[fold] = panel, genes
    for fit in sorted(fits['fits'], key=lambda x: (x['fold'], x['seed'], x['condition'])):
        panel, genes = metadata[fit['fold']]
        for label, filename in [('selected', 'selected.npz'), ('epoch400', 'checkpoint_0400.npz')]:
            path = ROOT/fit['run']/filename
            W = np.load(path)['W'].astype(float)
            assert W.shape == (8, 2000)
            if label == 'selected' and fit['best_epoch'] == 400:
                selected_values = np.load(path)
                terminal_values = np.load(ROOT/fit['run']/'checkpoint_0400.npz')
                for name in ['W', 'b']:
                    np.testing.assert_array_equal(selected_values[name], terminal_values[name])
                exact_400_controls += 1
            geometry = checked_geometry(W)
            identity = {key: fit[key] for key in ['fold', 'seed', 'condition']}
            identity['checkpoint'] = label
            s = geometry['singular_values']
            models.append(identity | dict(checkpoint_path=str(path.relative_to(ROOT)),
                checkpoint_sha256=sha(path), rank=len(s),
                singular_values=json.dumps(s.tolist()),
                rank_cutoff=float(max(W.shape)*np.finfo(float).eps*s[0]) if len(s) else 0.,
                smallest_singular_value=float(s[-1]) if len(s) else 0.,
                largest_singular_value=float(s[0]) if len(s) else 0.,
                selected_epoch=fit['best_epoch']))
            for j, k in enumerate(panel):
                levels.append(identity | dict(marker_index=j, local_gene=int(k),
                    gene_id=str(genes.index[k]), symbol=str(genes.iloc[k].gene_symbols),
                    **{key: float(geometry[key][k]) for key in ['D', 'leverage', 'spectral_factor']}))
    levels = pd.DataFrame(levels)
    assert len(levels) == 14400 and len(models) == 720
    changes = contrasts(levels)
    assert len(changes) == 9600
    seed_changes, fold_changes = seed_average(changes, ['checkpoint', 'endpoint'], METRICS)
    seed_levels, fold_levels = seed_average(levels, ['checkpoint', 'condition'],
                                            ['D', 'leverage', 'spectral_factor'])
    primary = pd.read_csv(BASE/'analysis/fresh_seed_contrasts.csv').set_index('seed')
    for endpoint in ['H1', 'H2']:
        selected = seed_changes[(seed_changes.checkpoint == 'selected') & (seed_changes.endpoint == endpoint)]
        selected = selected.set_index('seed').sort_index()
        np.testing.assert_allclose(selected.D_change, primary[endpoint], atol=1e-12, rtol=1e-9)
    selected = seed_changes[seed_changes.checkpoint == 'selected'].set_index(['endpoint', 'seed'])
    terminal = seed_changes[seed_changes.checkpoint == 'epoch400'].set_index(['endpoint', 'seed'])
    shift = (terminal[METRICS]-selected[METRICS]).reset_index()
    assert len(shift) == 80
    level_selected = seed_levels[seed_levels.checkpoint == 'selected'].set_index(['condition', 'seed'])
    level_terminal = seed_levels[seed_levels.checkpoint == 'epoch400'].set_index(['condition', 'seed'])
    level_shift = level_terminal[['D', 'leverage', 'spectral_factor']]-level_selected[['D', 'leverage', 'spectral_factor']]
    for endpoint, a, b in [('H1', 'low', 'high'), ('H2', 'weighted', 'low')]:
        difference_in_differences = level_shift.loc[a].sort_index().D-level_shift.loc[b].sort_index().D
        np.testing.assert_allclose(shift[shift.endpoint == endpoint].set_index('seed').sort_index().D_change,
                                   difference_in_differences, atol=1e-12, rtol=1e-9)
    covariance_checks = []
    for (checkpoint, endpoint), group in seed_changes.groupby(['checkpoint', 'endpoint']):
        variance = float(group.D_change.var(ddof=1))
        matrix = np.cov(group[['allocation_component', 'spectral_component']].to_numpy(), rowvar=False, ddof=1)
        np.testing.assert_allclose(matrix.sum(), variance, atol=1e-20, rtol=1e-9)
        covariance_checks.append(dict(checkpoint=checkpoint, endpoint=endpoint,
            total_variance=variance, allocation_variance=float(matrix[0, 0]),
            spectral_variance=float(matrix[1, 1]), covariance=float(matrix[0, 1])))
    for name, table in [('marker_levels', levels), ('paired_marker_changes', changes),
                        ('seed_changes', seed_changes), ('fold_changes', fold_changes),
                        ('seed_levels', seed_levels), ('fold_levels', fold_levels),
                        ('checkpoint_seed_differences', shift), ('models', pd.DataFrame(models))]:
        table.to_csv(DEST/(name+'.csv'), index=False)
    answer = dict(status='complete', scope='Exploratory exact accounting, not causal mediation or a new primary test.',
        contrast_summary=summaries(seed_changes, ['checkpoint', 'endpoint'], METRICS),
        level_summary=summaries(seed_levels, ['checkpoint', 'condition'], ['D', 'leverage', 'spectral_factor']),
        checkpoint_shift_summary=summaries(shift, ['endpoint'], METRICS),
        rank_counts={str(k): int(v) for k, v in pd.Series([x['rank'] for x in models]).value_counts().items()},
        model_checkpoint_records=720, marker_level_rows=14400, marker_change_rows=9600,
        exact_selected_at_400_controls=exact_400_controls,
        zero_leverage_marker_levels=int((levels.leverage == 0).sum()),
        cross_zero_contrast_rows=int(changes.cross_zero_leverage.sum()),
        covariance_checks=covariance_checks,
        prior_inventory_count=len(inventory), prior_inventory_digest=inventory_digest,
        new_fits=0, input_hashes=hashes)
    for name, digest in hashes.items():
        assert sha(ROOT/name) == digest, name
    save(DEST/'RESULTS.json', answer)
    save(DEST/'DONE.json', dict(status='complete', utc=datetime.now(timezone.utc).isoformat(),
         results_sha256=sha(DEST/'RESULTS.json'), source_sha256=sha(Path(__file__)), new_fits=0))
    print(json.dumps({key: value for key, value in answer.items()
                      if key not in ['input_hashes', 'level_summary']}, indent=2))


class Fixtures(unittest.TestCase):
    def test_zeros_and_rank_deficiency(self):
        zero = checked_geometry(np.zeros((2, 4)))
        for key in ['D', 'leverage', 'spectral_factor']:
            np.testing.assert_array_equal(zero[key], np.zeros(4))
        value = checked_geometry(np.array([[1., 2., 0.], [2., 4., 0.]]))
        self.assertEqual(len(value['singular_values']), 1)
        self.assertEqual(value['D'][2], 0)

    def test_invariances_and_isotropic_rows(self):
        rng = np.random.default_rng(7)
        W = rng.normal(size=(4, 20)); base = checked_geometry(W)
        rotation = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        for transformed in [3*W, rotation@W]:
            other = checked_geometry(transformed)
            for key in ['D', 'leverage', 'spectral_factor']:
                np.testing.assert_allclose(base[key], other[key], atol=1e-12)
        _, _, V = np.linalg.svd(W, full_matrices=False)
        equal = checked_geometry(V)
        np.testing.assert_allclose(equal['D'], equal['leverage'], atol=1e-12)

    def test_fixed_rowspace_anisotropy(self):
        W = np.array([[1., 0., 1., 1.], [0., 1., 1., -1.]]) / np.sqrt(3)
        a = checked_geometry(W); b = checked_geometry(np.diag([1., 4.])@W)
        np.testing.assert_allclose(a['leverage'], b['leverage'], atol=1e-12)
        self.assertGreater(np.max(np.abs(a['D']-b['D'])), .1)
        allocation, spectral = split_change(a['leverage'], a['spectral_factor'],
                                            b['leverage'], b['spectral_factor'])
        np.testing.assert_allclose(allocation, 0, atol=1e-12)
        np.testing.assert_allclose(spectral, b['D']-a['D'], atol=1e-12)

    def test_random_pair_accounting(self):
        rng = np.random.default_rng(12)
        a = checked_geometry(rng.normal(size=(4, 20)))
        b = checked_geometry(rng.normal(size=(4, 20)))
        allocation, spectral = split_change(a['leverage'], a['spectral_factor'],
                                            b['leverage'], b['spectral_factor'])
        np.testing.assert_allclose(allocation+spectral, b['D']-a['D'], atol=1e-12)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.self_test:
            unittest.main(argv=[sys.argv[0]], verbosity=2)
        else:
            run()
