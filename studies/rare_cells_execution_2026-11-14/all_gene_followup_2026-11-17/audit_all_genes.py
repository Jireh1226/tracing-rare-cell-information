"""Independent all-gene audit. Never imports analysis-producer helpers."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata, t
from threadpoolctl import threadpool_limits


def read_csv(path, **kwargs):
    """Preserve producer binary64 values and exact ties in decimal CSV rows."""
    return pd.read_csv(path, float_precision='round_trip', **kwargs)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def apportion(total, capacities):
    """Independent integer-remainder implementation of the frozen allocation."""
    denominator = sum(capacities.values())
    assert 0 <= total <= denominator
    result = {k: total*v//denominator for k, v in capacities.items()}
    priority = sorted(capacities, key=lambda k: (-(total*capacities[k] % denominator), k))
    for k in priority[:total-sum(result.values())]:
        result[k] += 1
    assert sum(result.values()) == total
    return result


def raw_moments(root, fold, obs):
    """Two-pass centered sparse moments; exact quotas; all three folds audited."""
    folder = root/f'data/processed/fold_{fold}'
    x = sparse.load_npz(folder/'expression_log1p.npz').astype(np.float64).tocsr()
    parts = np.load(folder/'partitions.npz')
    train = parts['train']
    for key in ('probe', 'validation', 'test'):
        assert not np.intersect1d(train, parts[key]).size
    groups = {}
    donors = obs.donor_id.astype(str).to_numpy()
    labels = obs.AuthorCellType.astype(str).to_numpy()
    for i in train:
        groups.setdefault((donors[i], labels[i]), []).append(i)
    capacities = {k: len(rows) for k, rows in groups.items()}
    pos = {k: n for k, n in capacities.items() if k[1] == 'cDC2'}
    neg = {k: n for k, n in capacities.items() if k[1] != 'cDC2'}
    hp = apportion(1000, pos)
    lp = apportion(100, hp)
    ln = apportion(19900, neg)
    hn = apportion(19000, ln)
    quotas = {'high': hp | hn, 'low': lp | ln}
    keys = sorted(groups)
    means, variances = [], []
    # Center explicitly in small gene blocks to avoid second-moment cancellation.
    for key in keys:
        a = x[groups[key]]
        mu = np.asarray(a.mean(axis=0)).ravel()
        var = np.empty(x.shape[1])
        for start in range(0, x.shape[1], 64):
            stop = min(start+64, x.shape[1])
            block = a[:, start:stop].toarray()
            var[start:stop] = np.mean((block-mu[start:stop])**2, axis=0)
        means.append(mu)
        variances.append(var)
    means, variances = np.array(means), np.array(variances)
    result = {}
    for condition, quota in quotas.items():
        weights = np.array([quota[k]/20000 for k in keys])
        assert abs(weights.sum()-1) < 1e-14
        mu = weights @ means
        var = weights @ (variances+(means-mu)**2)
        result[condition+'_mean'] = mu
        result[condition+'_variance'] = var
        result['within_'+condition] = weights@variances
        result['between_'+condition] = weights@((means-mu)**2)
    for seed in range(10000, 10040):
        samples = np.load(root/f'primary_resolution_2026-11-15/samples/f{fold}_s{seed}.npz')
        for condition, quota in quotas.items():
            sample = samples[condition]
            assert len(sample) == len(np.unique(sample)) == 20000
            assert np.isin(sample, train).all()
            counts = {}
            for i in sample:
                key = donors[i], labels[i]
                counts[key] = counts.get(key, 0)+1
            assert all(counts.get(k, 0) == n for k, n in quota.items())
        low, high = samples['low'], samples['high']
        assert np.isin(low[labels[low] == 'cDC2'], high).all()
        assert np.isin(high[labels[high] != 'cDC2'], low).all()
    return result


def direct_geometry(w):
    w = np.asarray(w, dtype=np.float64)
    assert w.ndim == 2 and np.isfinite(w).all()
    # Direct Gram-column D, independently of the producer's spectral formula.
    norm2 = (w*w).sum(axis=0)
    denominator = np.sum(w*((w@w.T)@w), axis=0)
    d = np.divide(norm2**2, denominator, out=np.zeros(w.shape[1]), where=denominator > 0)
    _, s, vt = np.linalg.svd(w, full_matrices=False)
    rank = int(np.sum(s > max(w.shape)*np.finfo(float).eps*s[0]))
    p = np.square(vt[:rank]).sum(axis=0)
    # Literal zero columns can receive tiny SVD-coordinate roundoff.
    p[np.all(w == 0, axis=0)] = 0.
    r = np.divide(d, p, out=np.zeros(w.shape[1]), where=p > 0)
    np.testing.assert_allclose(p.sum(), rank, atol=1e-10)
    assert np.all(d >= 0) and np.all(d <= p+1e-10) and np.all(p <= 1+1e-10)
    return {'D': d, 'leverage': p, 'spectral_factor': r}, rank


def geometry(path):
    w = np.load(path)['W'].astype(np.float64)
    assert w.shape == (8, 2000)
    return direct_geometry(w)


def rho(x, y, covariates=None):
    a, b = rankdata(x), rankdata(y)
    if covariates is not None:
        z = np.column_stack([np.ones(len(a))]+[rankdata(c) for c in covariates])
        # Independent projection via pseudoinverse, not producer residual helper.
        a = a-z@(np.linalg.pinv(z, rcond=1e-12)@a)
        b = b-z@(np.linalg.pinv(z, rcond=1e-12)@b)
        for residual, original in [(a, rankdata(x)), (b, rankdata(y))]:
            if np.linalg.norm(residual) < 1e-12*np.linalg.norm(original-original.mean()):
                return np.nan
    assert np.ptp(a) > 0 and np.ptp(b) > 0
    return float(np.corrcoef(a, b)[0, 1])


def interval(a):
    a = np.asarray(a)
    assert a.shape == (40,) and np.isfinite(a).all()
    mean = float(a.mean())
    half = float(t.ppf(.975, 39)*a.std(ddof=1)/np.sqrt(40))
    return {'mean': mean, 'lower': mean-half, 'upper': mean+half}


def tests():
    csv_values = np.array([0.12345678901234567, 0.12345678901234568, 1.2345678901234567e-8])
    encoded = io.StringIO()
    pd.DataFrame({'value': csv_values}).to_csv(encoded, index=False)
    encoded.seek(0)
    np.testing.assert_array_equal(read_csv(encoded).value.to_numpy(), csv_values)
    assert apportion(3, {('a', 'x'): 4, ('b', 'x'): 4}) == {('a', 'x'): 2, ('b', 'x'): 1}
    assert apportion(1, apportion(3, {'a': 4, 'b': 4})) == {'a': 1, 'b': 0}
    a = np.arange(9)
    np.testing.assert_allclose(rho(a, -a), -1)
    np.testing.assert_allclose(rho(a, a), 1)
    assert np.isnan(rho(a, a, [a]))
    w = np.array([[1., 0, 1, 1], [0, 1, 1, -1]])/np.sqrt(3)
    g, rank = direct_geometry(w)
    other, _ = direct_geometry(np.diag([1., 4.])@w)
    np.testing.assert_allclose(g['D'], g['leverage'], atol=1e-12)
    np.testing.assert_allclose(g['leverage'], other['leverage'], atol=1e-12)
    assert np.max(np.abs(g['D']-other['D'])) > .1
    allocation = (g['spectral_factor']+other['spectral_factor'])/2*(other['leverage']-g['leverage'])
    spectral = (g['leverage']+other['leverage'])/2*(other['spectral_factor']-g['spectral_factor'])
    np.testing.assert_allclose(allocation+spectral, other['D']-g['D'], atol=1e-12)
    zero, rank = direct_geometry(np.zeros((2, 4)))
    assert rank == 0 and not np.any(zero['D'])
    deficient, rank = direct_geometry(np.array([[1., 2, 0], [2., 4, 0]]))
    assert rank == 1 and deficient['D'][-1] == 0
    assert deficient['leverage'][-1] == deficient['spectral_factor'][-1] == 0
    # Mixture decomposition matches a direct weighted population fixture.
    groups = [np.array([1., 3]), np.array([2., 8., 11.])]
    weights = np.array([.3, .7])
    mu = np.array([g.mean() for g in groups])
    mean = weights@mu
    var = weights@np.array([g.var()+(m-mean)**2 for g, m in zip(groups, mu)])
    direct = sum(w*np.mean((g-mean)**2) for w, g in zip(weights, groups))
    np.testing.assert_allclose(var, direct)
    print('Independent fixtures PASS', flush=True)


def run(root):
    root = root.resolve()
    base = root/'all_gene_followup_2026-11-17'
    out = base/'output'
    assert (out/'DONE.json').exists(), 'Producer must be complete before independent audit'
    destination = out/'INDEPENDENT_AUDIT.json'
    assert not destination.exists(), 'Do not overwrite an existing independent audit'
    exposure = read_csv(out/'exposure.csv')
    changes = read_csv(out/'geometry_changes.csv')
    baseline = read_csv(out/'baseline_geometry.csv')
    models = read_csv(out/'models.csv')
    folds = read_csv(out/'fold_associations.csv')
    seeds = read_csv(out/'seed_associations.csv')
    panel = read_csv(out/'panel_reconstruction.csv')
    totals = read_csv(out/'all_gene_totals.csv')
    gene_means = read_csv(out/'gene_mean_changes.csv')
    summary = json.loads((out/'SUMMARY.json').read_text())
    done = json.loads((out/'DONE.json').read_text())
    start = json.loads((out/'START.json').read_text())
    assert done['status'] == summary['status'] == 'complete'
    assert done['summary_sha256'] == sha(out/'SUMMARY.json')
    assert start['input_hashes'] == summary['input_hashes']
    auditor_name = 'all_gene_followup_2026-11-17/audit_all_genes.py'
    original_auditor_hash = summary['input_hashes'][auditor_name]
    current_auditor_hash = sha(Path(__file__))
    repair = None
    if current_auditor_hash != original_auditor_hash:
        archived = base/'audit_before_csv_fix.py'
        assert sha(archived) == original_auditor_hash, 'Original hashed auditor must be preserved'
        ordinary = pd.read_csv(out/'exposure.csv')
        discrepancies = []
        for fold in range(3):
            for label, column in [('nonpanel_support', 'eligible'), ('panel_support', 'panel_member')]:
                original_rows = ordinary[(ordinary.fold == fold) & ordinary[column] & (ordinary.V_high > 0)]
                exact_rows = exposure[(exposure.fold == fold) & exposure[column] & (exposure.V_high > 0)]
                old, new = original_rows.exposure.to_numpy(), exact_rows.exposure.to_numpy()
                discrepancies.append({'fold': fold, 'subset': label,
                                      'default_unique': int(len(np.unique(old))),
                                      'round_trip_unique': int(len(np.unique(new))),
                                      'changed_binary64_values': int(np.sum(old != new)),
                                      'max_absolute_parser_difference': float(np.max(np.abs(old-new)))})
        repair = {'reason': 'Default pandas CSV parsing alters binary64 values and exact rank ties; use round_trip parsing. Literal zero-column leverage is explicitly zeroed to implement the existing specification.',
                  'original_source_sha256': original_auditor_hash,
                  'current_source_sha256': current_auditor_hash,
                  'archived_original': str(archived.relative_to(root)),
                  'scientific_settings_changed': False, 'producer_rerun': False,
                  'parser_discrepancies': discrepancies}

    def verify_inputs():
        for name, digest in summary['input_hashes'].items():
            source = base/'audit_before_csv_fix.py' if repair and name == auditor_name else root/name
            assert sha(source) == digest, name

    verify_inputs()
    for name, digest in summary['output_hashes'].items():
        assert sha(out/name) == digest, name
    lock = json.loads((root/'primary_resolution_2026-11-15/LOCK.json').read_text())
    for name, digest in lock['sample_hashes'].items():
        assert sha(root/name) == digest
    for name, digest in lock['hashes'].items():
        if name in summary['input_hashes']:
            assert summary['input_hashes'][name] == digest
    assert len(exposure) == len(baseline) == 6000
    assert len(changes) == 240000 and len(models) == 255
    assert len(totals) == 120 and len(gene_means) == 6000
    assert not exposure.duplicated(['fold', 'local_gene']).any()
    assert not changes.duplicated(['fold', 'seed', 'local_gene']).any()
    assert not models.duplicated(['fold', 'seed', 'condition']).any()
    obs = read_csv(root/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    manifests = [json.loads((root/f'data/processed/fold_{f}/manifest.json').read_text()) for f in range(3)]
    genes = [read_csv(root/f'data/processed/fold_{f}/genes.csv', index_col=0) for f in range(3)]
    marker_sets = [{str(genes[f].index[j]) for j in manifests[f]['panel_local']['cDC2']} for f in range(3)]
    union = set.union(*marker_sets)
    assert len(union) == 25 and all(len(p) == 20 for p in marker_sets)
    checked_hashes = {}
    original_fits = json.loads((root/'results/main_fits_v1/SUMMARY.json').read_text())['fits']
    fresh_fits = json.loads((root/'primary_resolution_2026-11-15/FITS_DONE.json').read_text())['fits']
    fits = {(int(f['fold']), int(f['seed']), f['condition']): f for f in fresh_fits if f['condition'] in ('high', 'low')}
    assert len(fits) == 240
    references = {(int(f['fold']), int(f['seed']), f['condition']): f for f in original_fits
                  if f['width'] == 8 and f['condition'] == 'high' and f['model'] == 'relu' and f['width_role'] == 'primary'}
    assert len(references) == 15
    geometries = {}
    for key, fit in (fits | references).items():
        path = root/fit['run']/'selected.npz'
        digest = sha(path)
        if 'selected_sha256' in fit:
            assert digest == fit['selected_sha256']
        result_path = root/fit['run']/'result.json'
        receipt = json.loads(result_path.read_text())
        assert digest == receipt['selected_sha256']
        geom, rank = geometry(path)
        geometries[key] = geom
        row = models[(models.fold == key[0]) & (models.seed == key[1]) & (models.condition == key[2])]
        assert len(row) == 1
        row = row.iloc[0]
        assert int(row['rank']) == rank and row['sha256'] == digest
        assert (root/row['path']).resolve() == path.resolve()
        np.testing.assert_allclose([row.total_D, row.total_leverage], [geom['D'].sum(), geom['leverage'].sum()], atol=2e-10)
        checked_hashes[str(path.relative_to(root))] = digest
    all_primary = []
    independent_associations = []
    for fold in range(3):
        exp = exposure[exposure.fold == fold].sort_values('local_gene')
        assert list(exp.local_gene) == list(range(2000))
        assert exp.gene_id.astype(str).tolist() == genes[fold].index.astype(str).tolist()
        assert np.array_equal(exp.union_panel.to_numpy(bool), exp.gene_id.astype(str).isin(union))
        assert np.array_equal(exp.panel_member.to_numpy(bool), exp.gene_id.astype(str).isin(marker_sets[fold]))
        moment = raw_moments(root, fold, obs)
        for output_col, independent_col in [('mean_high', 'high_mean'), ('mean_low', 'low_mean'),
                                             ('V_high', 'high_variance'), ('V_low', 'low_variance')]:
            np.testing.assert_allclose(exp[output_col], moment[independent_col], rtol=2e-10, atol=2e-12)
        for col in ('within_high', 'within_low', 'between_high', 'between_low'):
            np.testing.assert_allclose(exp[col], moment[col], rtol=2e-10, atol=2e-12)
        vh, vl = moment['high_variance'], moment['low_variance']
        valid = (vh > 0) & ~exp.gene_id.astype(str).isin(union).to_numpy()
        assert np.array_equal(valid, exp.eligible.to_numpy(bool))
        assert valid.sum() >= 3
        independent_e = np.divide(vh-vl, vh, out=np.full(2000, np.nan), where=vh > 0)
        np.testing.assert_allclose(exp.exposure, independent_e, rtol=2e-9, atol=2e-11, equal_nan=True)
        audits = [a for a in summary['exposure_audits'] if a['fold'] == fold]
        assert len(audits) == 1
        audit = audits[0]
        assert audit['eligible'] == valid.sum() and audit['excluded_union'] == exp.union_panel.sum()
        assert audit['zero_V_high_gene_ids'] == exp.gene_id[vh == 0].tolist()
        np.testing.assert_allclose(audit['zero_V_high_V_low'], vl[vh == 0])
        for name, mask in [('nonpanel_support', valid), ('panel_support', exp.panel_member.to_numpy(bool) & (vh > 0))]:
            support = independent_e[mask]
            saved = audit[name]
            assert saved['n'] == len(support)
            # Unique counts use producer E to avoid numerical-near-tie changes.
            assert saved['unique'] == len(np.unique(exp.exposure.to_numpy()[mask]))
            np.testing.assert_allclose([saved['minimum'], saved['maximum']], [support.min(), support.max()], atol=2e-11, rtol=2e-9)
            np.testing.assert_allclose(saved['quantiles'], np.quantile(support, [0, .1, .5, .9, 1]), atol=2e-11, rtol=2e-9)
        b = baseline[baseline.fold == fold].sort_values('local_gene')
        assert list(b.local_gene) == list(range(2000))
        assert b.gene_id.astype(str).tolist() == genes[fold].index.astype(str).tolist()
        historical = {metric: np.mean([geometries[(fold, s, 'high')][metric] for s in range(5)], axis=0)
                      for metric in ('D', 'leverage')}
        for metric in historical:
            np.testing.assert_allclose(b[metric], historical[metric], atol=2e-12, rtol=2e-10)
        sum_deltas = {}
        for seed in range(10000, 10040):
            c = changes[(changes.fold == fold) & (changes.seed == seed)].sort_values('local_gene')
            assert list(c.local_gene) == list(range(2000))
            assert c.gene_id.astype(str).tolist() == genes[fold].index.astype(str).tolist()
            high, low = geometries[(fold, seed, 'high')], geometries[(fold, seed, 'low')]
            delta = {metric+'_change': low[metric]-high[metric] for metric in ('D', 'leverage', 'spectral_factor')}
            delta['allocation_component'] = (low['spectral_factor']+high['spectral_factor'])/2*delta['leverage_change']
            delta['spectral_component'] = (low['leverage']+high['leverage'])/2*delta['spectral_factor_change']
            np.testing.assert_allclose(delta['allocation_component']+delta['spectral_component'], delta['D_change'], atol=2e-12)
            for metric in delta:
                np.testing.assert_allclose(c[metric], delta[metric], atol=2e-12, rtol=2e-9)
                sum_deltas[metric] = sum_deltas.get(metric, np.zeros(2000))+delta[metric]
            total = totals[(totals.fold == fold) & (totals.seed == seed)]
            assert len(total) == 1
            for metric, array in delta.items():
                np.testing.assert_allclose(total[metric].iloc[0], array.sum(), atol=2e-10, rtol=2e-9)
            np.testing.assert_allclose(total.leverage_change.iloc[0], total.rank_change.iloc[0], atol=2e-10)
            for condition, geom in [('high', high), ('low', low)]:
                for metric in geom:
                    np.testing.assert_allclose(c[condition+'_'+metric], geom[metric], atol=2e-12, rtol=2e-9)
            h1 = float(delta['D_change'][manifests[fold]['panel_local']['cDC2']].mean())
            p = panel[(panel.fold == fold) & (panel.seed == seed)]
            assert len(p) == 1
            np.testing.assert_allclose(p.H1.iloc[0], h1, atol=2e-12)
            all_primary.append({'fold': fold, 'seed': seed, 'H1': h1})
            selected_rows = folds[(folds.fold == fold) & (folds.seed == seed)]
            assert len(selected_rows) == 7
            for _, row in selected_rows.iterrows():
                assert row.metric in delta
                assert row.method in ('raw', 'partial_rank')
                controls = None
                if row.method != 'raw':
                    assert row.metric in ('D_change', 'leverage_change')
                    metric = row.metric.removesuffix('_change')
                    controls = [exp.V_high.to_numpy()[valid], exp.mean_high.to_numpy()[valid], b[metric].to_numpy()[valid]]
                # Verify ranks from the saved numeric rows, after independent raw
                # recomputation above, to preserve their exact tie convention.
                value = rho(exp.exposure.to_numpy()[valid], c[row.metric].to_numpy()[valid], controls)
                assert bool(row.defined) == bool(np.isfinite(value))
                np.testing.assert_allclose(row.rho, value, atol=2e-9, rtol=2e-9, equal_nan=True)
                if controls is not None and np.isfinite(value):
                    z = np.column_stack([np.ones(valid.sum())]+[rankdata(control) for control in controls])
                    singular = np.linalg.svd(z, compute_uv=False)
                    design_rank = int(np.sum(singular > 1e-12*singular[0]))
                    assert int(row.design_rank) == design_rank
                independent_associations.append({'fold': fold, 'seed': seed, 'metric': row.metric, 'method': row.method, 'rho': value})
        gm = gene_means[gene_means.fold == fold].sort_values('local_gene')
        assert gm.gene_id.tolist() == exp.gene_id.tolist()
        for metric, values in sum_deltas.items():
            np.testing.assert_allclose(gm[metric], values/40, atol=2e-12, rtol=2e-9)
        for col in exp.columns:
            if pd.api.types.is_numeric_dtype(exp[col]):
                np.testing.assert_allclose(gm[col], exp[col], equal_nan=True)
            else:
                assert gm[col].fillna('').tolist() == exp[col].fillna('').tolist()
        print(f'Independent fold {fold}: TRAIN moments, 40 paired quotas, geometry and associations PASS', flush=True)
    h1s = pd.DataFrame(all_primary).groupby('seed').H1.mean()
    prior = read_csv(root/'primary_resolution_2026-11-15/analysis/fresh_seed_contrasts.csv').set_index('seed').sort_index()
    np.testing.assert_allclose(h1s.sort_index(), prior.H1, atol=2e-12)
    calculations = pd.DataFrame(independent_associations)
    seed_rows = []
    for (seed, metric, method), g in calculations.groupby(['seed', 'metric', 'method']):
        assert len(g) == 3
        complete = calculations[(calculations.metric == metric) & (calculations.method == method)].rho.notna().all()
        value = g.rho.mean() if complete else np.nan
        expected = seeds[(seeds.seed == seed) & (seeds.metric == metric) & (seeds.method == method)]
        assert len(expected) == 1
        assert bool(expected.defined.iloc[0]) == bool(complete)
        np.testing.assert_allclose(expected.rho.iloc[0], value, atol=2e-9, rtol=2e-9, equal_nan=True)
        seed_rows.append({'seed': seed, 'metric': metric, 'method': method, 'rho': value})
    independent_seeds = pd.DataFrame(seed_rows)
    assert len(seeds) == len(independent_seeds) == 280
    assert len(summary['summaries']) == 28
    for entry in summary['summaries']:
        pooled = entry['fold'] == 'pooled'
        source = independent_seeds if pooled else calculations
        selected = source[(source.metric == entry['metric']) & (source.method == entry['method'])]
        if not pooled:
            selected = selected[selected.fold == entry['fold']]
        assert len(selected) == 40
        complete = calculations[(calculations.metric == entry['metric']) & (calculations.method == entry['method'])].rho.notna().all()
        assert entry['defined'] == bool(complete)
        if complete:
            independently = interval(selected.sort_values('seed').rho)
            for field in ('mean', 'lower', 'upper'):
                np.testing.assert_allclose(entry[field], independently[field], atol=2e-9, rtol=2e-9)
    primary = interval(independent_seeds[(independent_seeds.metric == 'D_change') & (independent_seeds.method == 'raw')].sort_values('seed').rho)
    for field in primary:
        np.testing.assert_allclose(summary['primary'][field], primary[field], atol=2e-9, rtol=2e-9)
    decision = 'negative' if primary['upper'] < 0 else 'positive' if primary['lower'] > 0 else 'unresolved'
    assert summary['primary_direction'] == decision
    for name, digest in checked_hashes.items():
        assert sha(root/name) == digest
    verify_inputs()
    for name, digest in summary['output_hashes'].items():
        assert sha(out/name) == digest
    result = {'status': 'PASS', 'independent_producer_imports': False, 'fresh_models': 240,
              'historical_models': 15, 'fold_full_train_moments': 3, 'paired_sample_manifests': 120,
              'gene_change_rows': 240000, 'fold_associations': len(calculations),
              'seed_associations': len(independent_seeds), 'original_H1_identity': True,
              'source_sha256': sha(Path(__file__)), 'summary_sha256': sha(out/'SUMMARY.json'),
              'implementation_repair': repair,
              'checked_geometry_hashes': checked_hashes}
    with destination.open('x') as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'checked_geometry_hashes'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--root', type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.test:
            tests()
        elif args.root is not None:
            run(args.root)
        else:
            parser.error('Specify --test or --root')
