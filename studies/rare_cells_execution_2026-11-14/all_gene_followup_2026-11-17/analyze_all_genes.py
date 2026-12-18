"""Bounded saved-encoder all-gene diagnostic; never fits models or uses a GPU."""
import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import unittest

for _key in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[_key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata, t
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
REMOTE_ROOT = Path('/work/rare-cell-study')
SEEDS = list(range(10000, 10040))
METRICS = ['D_change', 'leverage_change', 'spectral_factor_change',
           'allocation_component', 'spectral_component']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def read(path):
    return json.loads(Path(path).read_text())


def allocate(total, capacities):
    """Exact largest-remainder implementation from study_core.allocate."""
    keys = sorted(capacities)
    cap = np.array([capacities[k] for k in keys], dtype=int)
    if total < 0 or total > cap.sum():
        raise ValueError('Insufficient capacity')
    if total == 0:
        return {k: 0 for k in keys}
    ideal = total * cap / cap.sum()
    counts = np.floor(ideal).astype(int)
    order = sorted(range(len(keys)), key=lambda i: (-(ideal[i]-counts[i]), keys[i]))
    for i in order[:total-int(counts.sum())]:
        counts[i] += 1
    assert counts.sum() == total and (counts <= cap).all()
    return dict(zip(keys, counts.tolist()))


def quotas(capacities, n=20000):
    assert n % 200 == 0
    positive = {k: v for k, v in capacities.items() if k[1] == 'cDC2'}
    negative = {k: v for k, v in capacities.items() if k[1] != 'cDC2'}
    hp = allocate(n//20, positive)
    lp = allocate(n//200, hp)
    ln = allocate(n-n//200, negative)
    hn = allocate(n-n//20, ln)
    return {'high': hp | hn, 'low': lp | ln}


def groups_for(rows, donors, labels):
    groups = {}
    for row in np.asarray(rows, dtype=int):
        groups.setdefault((str(donors[row]), str(labels[row])), []).append(int(row))
    return {k: np.array(v, dtype=int) for k, v in sorted(groups.items())}


def mixture(means, variances, counts):
    means, variances, counts = (np.asarray(a, dtype=float) for a in (means, variances, counts))
    assert np.isfinite(means).all() and np.isfinite(variances).all()
    assert (variances >= 0).all() and (counts >= 0).all() and counts.sum() > 0
    weights = counts/counts.sum()
    mu = weights @ means
    within = weights @ variances
    between = weights @ np.square(means-mu)
    variance = within+between
    assert np.isfinite(variance).all() and (variance >= 0).all()
    return mu, variance, within, between


def stable_moments(matrix, rows, chunk=512):
    """Two-pass centered calculation; densifies training-row chunks only."""
    rows = np.asarray(rows, dtype=int)
    assert len(rows) > 0
    total = np.zeros(matrix.shape[1], dtype=float)
    for start in range(0, len(rows), chunk):
        block = matrix[rows[start:start+chunk]].toarray().astype(float)
        assert np.isfinite(block).all()
        total += block.sum(axis=0)
    mean = total/len(rows)
    ss = np.zeros_like(mean)
    for start in range(0, len(rows), chunk):
        block = matrix[rows[start:start+chunk]].toarray().astype(float)
        ss += np.square(block-mean).sum(axis=0)
    return mean, ss/len(rows)


def geometry(W):
    """Same SVD convention as mechanism_v5/readout_geometry.factorize."""
    W = np.asarray(W, dtype=float)
    assert W.ndim == 2 and np.isfinite(W).all()
    _, values, vectors = np.linalg.svd(W, full_matrices=False)
    cutoff = max(W.shape)*np.finfo(float).eps*values[0]
    keep = values > cutoff
    values, vectors = values[keep], vectors[keep]
    lam = values**2
    leverage = np.square(vectors).sum(axis=0)
    numerator = np.square((lam[:, None]*vectors**2).sum(axis=0))
    denominator = (lam[:, None]**2*vectors**2).sum(axis=0)
    D = np.divide(numerator, denominator, out=np.zeros(W.shape[1]), where=denominator > 0)
    factor = np.divide(D, leverage, out=np.zeros_like(D), where=leverage > 0)
    norm2 = np.square(W).sum(axis=0)
    # A literal zero coordinate has no direction. SVD may nevertheless return
    # roundoff-sized entries in this column of V; do not turn them into a
    # spurious nonzero leverage or spectral factor.
    zero_column = np.all(W == 0, axis=0)
    D[zero_column] = 0.
    leverage[zero_column] = 0.
    factor[zero_column] = 0.
    den = np.einsum('ij,ij->j', W, (W@W.T)@W)
    direct = np.divide(norm2**2, den, out=np.zeros_like(norm2), where=den > 0)
    np.testing.assert_allclose(D, direct, atol=1e-12, rtol=1e-9)
    np.testing.assert_allclose(D, leverage*factor, atol=1e-12, rtol=1e-9)
    np.testing.assert_allclose(leverage.sum(), len(values), atol=1e-9, rtol=1e-9)
    assert (D >= 0).all() and (D <= leverage+1e-10).all()
    assert (leverage <= 1+1e-10).all() and (factor <= 1+1e-10).all()
    norms = np.sqrt(norm2)
    nonzero = norms[norms > 0]
    negligible = norms < 1e-6*np.median(nonzero) if len(nonzero) else np.ones_like(norms, dtype=bool)
    return dict(D=D, leverage=leverage, spectral_factor=factor, norm=norms,
                negligible=negligible, singular_values=values, cutoff=float(cutoff), rank=len(values))


def changes(high, low):
    p0, p1 = high['leverage'], low['leverage']
    r0, r1 = high['spectral_factor'], low['spectral_factor']
    allocation = (r1+r0)/2*(p1-p0)
    spectral = (p1+p0)/2*(r1-r0)
    delta = low['D']-high['D']
    np.testing.assert_allclose(allocation+spectral, delta, atol=1e-12, rtol=1e-9)
    np.testing.assert_allclose((p1-p0).sum(), low['rank']-high['rank'], atol=1e-9)
    return dict(D_change=delta, leverage_change=p1-p0, spectral_factor_change=r1-r0,
                allocation_component=allocation, spectral_component=spectral)


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    assert x.shape == y.shape and len(x) >= 3 and np.isfinite(x).all() and np.isfinite(y).all()
    x, y = x-x.mean(), y-y.mean()
    norms = np.linalg.norm(x)*np.linalg.norm(y)
    if norms == 0:
        raise ValueError('Undefined correlation: constant variable')
    return float(np.clip(x@y/norms, -1., 1.))


def spearman(x, y):
    return correlation(rankdata(x, method='average'), rankdata(y, method='average'))


def partial_rank(x, y, covariates):
    rx, ry = rankdata(x, method='average'), rankdata(y, method='average')
    rc = np.column_stack([rankdata(c, method='average') for c in covariates])
    # Center/scale improves conditioning without changing fitted column space.
    rc -= rc.mean(axis=0)
    scale = np.linalg.norm(rc, axis=0)
    rc = np.divide(rc, scale, out=np.zeros_like(rc), where=scale > 0)
    design = np.column_stack([np.ones(len(x))/np.sqrt(len(x)), rc])
    coef, _, rank, _ = np.linalg.lstsq(design, np.column_stack([rx, ry]), rcond=1e-12)
    residual = np.column_stack([rx, ry])-design@coef
    threshold = 1e-12
    if any(np.linalg.norm(v-v.mean()) == 0 or np.linalg.norm(residual[:, j]) <= threshold*np.linalg.norm(v-v.mean())
           for j, v in enumerate([rx, ry])):
        raise ValueError('Undefined partial correlation: degenerate residual ranks', int(rank))
    return correlation(residual[:, 0], residual[:, 1]), int(rank)


def interval(values):
    values = np.asarray(values, dtype=float)
    assert len(values) == 40 and np.isfinite(values).all()
    sd = values.std(ddof=1)
    half = t.ppf(.975, 39)*sd/np.sqrt(40)
    mean = values.mean()
    return dict(n=40, mean=float(mean), sd=float(sd), lower=float(mean-half), upper=float(mean+half))


class Fixtures(unittest.TestCase):
    def test_mixture(self):
        means = np.array([[1., 0], [4., 2.]])
        variances = np.array([[1., 0], [4., 0]])
        mu, var, within, between = mixture(means, variances, [1, 3])
        np.testing.assert_allclose(mu, [3.25, 1.5])
        np.testing.assert_allclose(var, [4.9375, .75])
        np.testing.assert_allclose(var, within+between)
        a = np.array([[0., 0], [2., 0], [2., 2], [6., 2], [2., 2], [6., 2], [2., 2], [6., 2]])
        np.testing.assert_allclose(var, a.var(axis=0))
        m, v = stable_moments(sparse.csr_matrix(a), np.arange(len(a)), chunk=3)
        np.testing.assert_allclose(m, a.mean(axis=0))
        np.testing.assert_allclose(v, a.var(axis=0))
        _, zero, _, _ = mixture([[0., 2.], [0., 2.]], [[0., 0.], [0., 0.]], [1, 3])
        np.testing.assert_array_equal(zero > 0, [False, False])

    def test_quota_pairing(self):
        cap = {('a', 'cDC2'): 103, ('b', 'cDC2'): 117, ('a', 'other'): 5033, ('b', 'other'): 6177}
        q = quotas(cap, n=2000)
        for c, target in [('high', 100), ('low', 10)]:
            self.assertEqual(sum(q[c].values()), 2000)
            self.assertEqual(sum(v for k, v in q[c].items() if k[1] == 'cDC2'), target)
        for k in cap:
            self.assertLessEqual(q['low'][k], q['high'][k]) if k[1] == 'cDC2' else self.assertLessEqual(q['high'][k], q['low'][k])

    def test_geometry(self):
        rng = np.random.default_rng(51)
        W = rng.normal(size=(8, 50))
        W[:, 0] = 0
        a, b = geometry(W), geometry(W*rng.uniform(.8, 1.2, size=W.shape))
        self.assertEqual(a['D'][0], 0)
        changes(a, b)
        ortho = np.linalg.qr(rng.normal(size=(50, 8)))[0].T
        g = geometry(ortho)
        np.testing.assert_allclose(g['D'], g['leverage'], atol=1e-12)
        z = geometry(np.zeros((8, 50)))
        self.assertEqual(z['rank'], 0)
        rankone = geometry(np.ones((8, 50)))
        self.assertEqual(rankone['rank'], 1)

    def test_ranks(self):
        x = np.array([0, 0, 1, 2, 4, 6.])
        self.assertAlmostEqual(spearman(x, -x), -1.)
        self.assertAlmostEqual(spearman(x, x), 1.)
        self.assertAlmostEqual(spearman([1, 2, 3], [3, 2, 1]), -1.)
        with self.assertRaises(ValueError):
            spearman(np.ones(6), x)
        with self.assertRaises(ValueError):
            partial_rank(x, -x, [x])
        rng = np.random.default_rng(9)
        a, b, c = rng.normal(size=(3, 40))
        rho, rank = partial_rank(a, b, [c, c, np.ones(40)])
        self.assertTrue(np.isfinite(rho))
        self.assertEqual(rank, 2)


def run(root):
    out = HERE/'output'
    out.mkdir(exist_ok=False)
    base = root/'primary_resolution_2026-11-15'
    lock = read(base/'LOCK.json')
    fresh_receipt = read(base/'FITS_DONE.json')
    assert fresh_receipt['status'] == 'complete'
    fresh = [r for r in fresh_receipt['fits'] if r['condition'] in ['high', 'low']]
    assert len(fresh) == 240
    assert {(r['fold'], r['seed'], r['condition']) for r in fresh} == {
        (f, s, c) for f in range(3) for s in SEEDS for c in ['high', 'low']}
    historic = [r for r in read(root/'results/main_fits_v1/SUMMARY.json')['fits']
                if r['model'] == 'relu' and r['condition'] == 'high' and r['width'] == 8
                and r['width_role'] == 'primary']
    assert len(historic) == 15
    assert {(r['fold'], r['seed']) for r in historic} == {(f, s) for f in range(3) for s in range(5)}
    paths = [HERE/'SPEC.md', Path(__file__), HERE/'audit_all_genes.py', base/'LOCK.json',
             base/'FITS_DONE.json', base/'DONE.json', base/'AUDIT_EXECUTION.json',
             base/'INDEPENDENT_AUDIT.json', base/'analysis/fresh_seed_contrasts.csv',
             root/'results/main_fits_v1/SUMMARY.json', root/'data/raw/hca_observations.csv.gz',
             root/'scripts/study_core.py', root/'mechanism_v5/readout_geometry.py']
    assert read(base/'DONE.json')['status'] == 'complete'
    assert read(base/'AUDIT_EXECUTION.json')['status'] == 'PASS'
    assert read(base/'INDEPENDENT_AUDIT.json')['status'] == 'PASS'
    assert fresh_receipt['lock_sha256'] == digest(base/'LOCK.json')
    for fold in range(3):
        data = root/f'data/processed/fold_{fold}'
        paths += [data/name for name in ['expression_log1p.npz', 'partitions.npz', 'manifest.json', 'genes.csv']]
        paths += [base/f'samples/f{fold}_s{seed}.npz' for seed in SEEDS]
    paths += [root/r['run']/'selected.npz' for r in fresh+historic]
    hashes = {str(p.relative_to(root)): digest(p) for p in paths}
    for rel, expected in lock['hashes'].items():
        if rel in hashes:
            assert hashes[rel] == expected, rel
    for rel, expected in lock['sample_hashes'].items():
        assert hashes[rel] == expected, rel
    for r in fresh+historic:
        assert hashes[str(Path(r['run'])/'selected.npz')] == r['selected_sha256']
    save(out/'START.json', dict(utc=datetime.now(timezone.utc).isoformat(), input_hashes=hashes,
                               encoders=255, new_fits=0, threads=1, gpu_disabled=True))
    obs = pd.read_csv(root/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    donors, labels = obs.donor_id.to_numpy(), obs.AuthorCellType.to_numpy()
    metadata, union = {}, set()
    for fold in range(3):
        data = root/f'data/processed/fold_{fold}'
        genes = pd.read_csv(data/'genes.csv', index_col=0)
        ids = genes.index.astype(str).to_numpy()
        panel = np.asarray(read(data/'manifest.json')['panel_local']['cDC2'], dtype=int)
        assert len(ids) == len(set(ids)) == 2000 and len(panel) == len(set(panel)) == 20
        metadata[fold] = genes, ids, panel
        union.update(ids[panel])
    assert len(union) == 25
    exposure_rows, stratum_rows, baseline_rows, model_rows = [], [], [], []
    change_tables, association_rows, panel_rows, total_rows, exposure_audits = [], [], [], [], []
    for fold in range(3):
        data = root/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(data/'expression_log1p.npz').tocsr()
        assert matrix.shape == (len(obs), 2000)
        parts = np.load(data/'partitions.npz')
        train = parts['train']
        forbidden = np.concatenate([parts[k] for k in ['probe', 'validation', 'test']])
        assert len(np.unique(train)) == len(train) and not np.intersect1d(train, forbidden).size
        groups = groups_for(train, donors, labels)
        cap = {k: len(v) for k, v in groups.items()}
        q = quotas(cap)
        for seed in SEEDS:
            saved = np.load(base/f'samples/f{fold}_s{seed}.npz')
            for condition in ['high', 'low']:
                rows = saved[condition]
                assert len(rows) == len(np.unique(rows)) == 20000
                assert np.isin(rows, train).all() and not np.intersect1d(rows, forbidden).size
                observed = groups_for(rows, donors, labels)
                assert all(len(observed.get(k, [])) == q[condition][k] for k in groups)
                assert set(observed) <= set(groups)
            low, high = saved['low'], saved['high']
            assert np.isin(low[labels[low] == 'cDC2'], high).all()
            assert np.isin(high[labels[high] != 'cDC2'], low).all()
        genes, ids, panel = metadata[fold]
        means, variances = [], []
        for h, (key, rows) in enumerate(groups.items()):
            mu, var = stable_moments(matrix, rows)
            means.append(mu); variances.append(var)
            stratum_rows.append(pd.DataFrame(dict(fold=fold, stratum=h, donor=key[0], celltype=key[1],
                capacity=cap[key], high_quota=q['high'][key], low_quota=q['low'][key],
                local_gene=np.arange(2000), gene_id=ids, mean=mu, variance=var)))
        mh, vh, wh, bh = mixture(means, variances, [q['high'][k] for k in groups])
        ml, vl, wl, bl = mixture(means, variances, [q['low'][k] for k in groups])
        exposure = np.divide(vh-vl, vh, out=np.full(2000, np.nan), where=vh > 0)
        union_mask = np.isin(ids, sorted(union))
        eligible = (~union_mask) & (vh > 0)
        assert eligible.sum() >= 3
        exposure_rows.append(pd.DataFrame(dict(fold=fold, local_gene=np.arange(2000), gene_id=ids,
            symbol=genes.gene_symbols.to_numpy(), panel_member=np.isin(np.arange(2000), panel),
            union_panel=union_mask, eligible=eligible, mean_high=mh, mean_low=ml, V_high=vh, V_low=vl,
            exposure=exposure, within_high=wh, between_high=bh, within_low=wl, between_low=bl)))
        def support(mask):
            a = exposure[mask & (vh > 0)]
            return dict(n=int(len(a)), unique=int(len(np.unique(a))), minimum=float(a.min()) if len(a) else None,
                        maximum=float(a.max()) if len(a) else None, quantiles=np.quantile(a,[0,.1,.5,.9,1]).tolist() if len(a) else [])
        exposure_audits.append(dict(fold=fold, eligible=int(eligible.sum()), excluded_union=int(union_mask.sum()),
            zero_V_high_gene_ids=ids[vh == 0].tolist(), zero_V_high_V_low=vl[vh == 0].tolist(),
            nonpanel_support=support(eligible), panel_support=support(np.isin(np.arange(2000), panel)),
            clipped_variances=0, moment_algorithm='two-pass centered float64'))
        def load_geometry(r, historical):
            path = root/r['run']/'selected.npz'
            W = np.load(path)['W']
            assert W.shape == (8, 2000)
            g = geometry(W)
            model_rows.append(dict(fold=fold, seed=r['seed'], condition=r['condition'], historical=historical,
                path=str(path.relative_to(root)), sha256=digest(path), rank=g['rank'], cutoff=g['cutoff'],
                singular_values=json.dumps(g['singular_values'].tolist()), total_D=float(g['D'].sum()),
                total_leverage=float(g['leverage'].sum()), zero_columns=int((g['norm'] == 0).sum()),
                negligible_columns=int(g['negligible'].sum())))
            return g
        history = [load_geometry(r, True) for r in sorted(historic, key=lambda r:r['seed']) if r['fold'] == fold]
        baseline = {key: np.mean([g[key] for g in history], axis=0) for key in ['D', 'leverage']}
        baseline_rows.append(pd.DataFrame(dict(fold=fold, local_gene=np.arange(2000), gene_id=ids, **baseline)))
        for seed in SEEDS:
            pair = {r['condition']: load_geometry(r, False) for r in fresh if r['fold'] == fold and r['seed'] == seed}
            high, low = pair['high'], pair['low']
            delta = changes(high, low)
            table = dict(fold=fold, seed=seed, local_gene=np.arange(2000), gene_id=ids, **delta)
            for c, g in pair.items():
                table.update({c+'_'+key: g[key] for key in ['D','leverage','spectral_factor','norm','negligible']})
            table.update(zero_leverage_endpoint=(high['leverage'] == 0) | (low['leverage'] == 0),
                         cross_zero_leverage=(high['leverage'] == 0) != (low['leverage'] == 0))
            change_tables.append(pd.DataFrame(table))
            panel_rows.append(dict(fold=fold, seed=seed, H1=float(delta['D_change'][panel].mean())))
            total_rows.append(dict(fold=fold, seed=seed, **{k: float(v.sum()) for k, v in delta.items()},
                                   rank_change=low['rank']-high['rank']))
            for metric in METRICS:
                rho = spearman(exposure[eligible], delta[metric][eligible])
                association_rows.append(dict(fold=fold, seed=seed, metric=metric, method='raw', rho=rho,
                                             defined=True, design_rank=None, reason=''))
            for metric, key in [('D_change','D'), ('leverage_change','leverage')]:
                try:
                    rho, rank = partial_rank(exposure[eligible], delta[metric][eligible],
                                             [vh[eligible], mh[eligible], baseline[key][eligible]])
                    defined, reason = True, ''
                except ValueError as exc:
                    rho, rank, defined, reason = np.nan, int(exc.args[1]) if len(exc.args) > 1 else None, False, str(exc.args[0])
                association_rows.append(dict(fold=fold, seed=seed, metric=metric, method='partial_rank',
                                             rho=rho, defined=defined, design_rank=rank, reason=reason))
        print(json.dumps(dict(fold=fold, status='complete')), flush=True)
    associations = pd.DataFrame(association_rows)
    seed_rows, summaries = [], []
    for (metric, method), group in associations.groupby(['metric','method'], sort=True):
        all_defined = bool(group.defined.all())
        # One undefined sensitivity cell invalidates its entire summary, never selected rows.
        for seed, rows in group.groupby('seed', sort=True):
            assert len(rows) == 3 and set(rows.fold) == {0,1,2}
            seed_rows.append(dict(seed=seed, metric=metric, method=method, defined=all_defined,
                                  rho=float(rows.rho.mean()) if all_defined else np.nan))
        for fold, rows in group.groupby('fold', sort=True):
            summaries.append(dict(metric=metric, method=method, fold=int(fold), defined=all_defined,
                                  **(interval(rows.rho) if all_defined else {})))
        seed_values = [r['rho'] for r in seed_rows if r['metric'] == metric and r['method'] == method]
        summaries.append(dict(metric=metric, method=method, fold='pooled', defined=all_defined,
                              **(interval(seed_values) if all_defined else {})))
    panel_table = pd.DataFrame(panel_rows)
    reconstructed = panel_table.groupby('seed').H1.mean().reindex(SEEDS)
    original = pd.read_csv(base/'analysis/fresh_seed_contrasts.csv').set_index('seed').reindex(SEEDS)
    np.testing.assert_allclose(reconstructed, original.H1, atol=1e-12, rtol=1e-9)
    tables = {'exposure.csv':pd.concat(exposure_rows), 'stratum_moments.csv':pd.concat(stratum_rows),
              'baseline_geometry.csv':pd.concat(baseline_rows), 'models.csv':pd.DataFrame(model_rows),
              'geometry_changes.csv':pd.concat(change_tables), 'fold_associations.csv':associations,
              'seed_associations.csv':pd.DataFrame(seed_rows), 'panel_reconstruction.csv':panel_table,
              'all_gene_totals.csv':pd.DataFrame(total_rows), 'association_summary.csv':pd.DataFrame(summaries)}
    gene_means = tables['geometry_changes.csv'].groupby(['fold','local_gene','gene_id'], as_index=False)[METRICS].mean()
    tables['gene_mean_changes.csv'] = gene_means.merge(tables['exposure.csv'], on=['fold','local_gene','gene_id'],
                                                     validate='one_to_one')
    for name, frame in tables.items():
        with (out/name).open('x') as stream:
            frame.to_csv(stream, index=False)
    assert all(digest(root/path) == value for path,value in hashes.items())
    primary = next(r for r in summaries if r['metric'] == 'D_change' and r['method'] == 'raw' and r['fold'] == 'pooled')
    decision = 'negative' if primary['upper'] < 0 else 'positive' if primary['lower'] > 0 else 'unresolved'
    summary = dict(status='complete', primary=primary, primary_direction=decision, summaries=summaries,
        exposure_audits=exposure_audits, panel_union=sorted(union), encoders=255, new_fits=0,
        fresh_panel_reconstruction_max_error=float(np.max(np.abs(reconstructed-original.H1))),
        input_hashes=hashes, output_hashes={name:digest(out/name) for name in tables},
        scope='Conditional on fixed cohort, feature sets and historical baseline; no gene-independence inference')
    save(out/'SUMMARY.json', summary)
    save(out/'DONE.json', dict(status='complete', utc=datetime.now(timezone.utc).isoformat(),
                               summary_sha256=digest(out/'SUMMARY.json'), encoders=255, new_fits=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--root', type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.test:
            unittest.main(argv=['analyze_all_genes.py'], exit=True)
        else:
            if args.root is None:
                parser.error('--root is required unless --test is used')
            root = args.root.resolve()
            assert root == REMOTE_ROOT and Path.cwd().resolve() == root
            assert root.stat().st_uid == os.getuid() and HERE == root/'all_gene_followup_2026-11-17'
            run(root)
