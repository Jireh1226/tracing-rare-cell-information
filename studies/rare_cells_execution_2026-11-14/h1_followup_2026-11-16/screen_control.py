"""Single no-fit known-mean control screen on historical seed blocks."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np

ROOT = Path('/work/rare-cell-study')
OUT = ROOT/'h1_followup_2026-11-16'
OLD = ROOT/'primary_resolution_2026-11-15'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(name, value):
    with (OUT/name).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def allocation(total, capacities):
    """Independent scalar implementation of original fractional-remainder rule."""
    keys = sorted(capacities)
    capacity = sum(capacities.values())
    assert 0 <= total <= capacity
    if total == 0:
        return {k:0 for k in keys}
    ideal = {k:float(total*capacities[k])/capacity for k in keys}
    result = {k:math.floor(ideal[k]) for k in keys}
    order = sorted(keys, key=lambda k:(-(ideal[k]-result[k]), k))
    for k in order[:total-sum(result.values())]:
        result[k] += 1
    assert sum(result.values()) == total
    assert all(0 <= result[k] <= capacities[k] for k in keys)
    return result


def coefficient(y, z):
    if np.all(z == z[0]):
        return 0.
    yc, zc = y-y.mean(), z-z.mean()
    denominator = float(zc@zc)
    if denominator == 0:
        return 0.
    return float(zc@yc/denominator)


def crossfit(y, z):
    y, z = np.asarray(y, float), np.asarray(z, float)
    assert y.shape == z.shape and len(y) >= 3
    beta = np.array([coefficient(np.delete(y,j), np.delete(z,j)) for j in range(len(y))])
    adjusted = y-beta*z  # Z has known mean zero; do not subtract fitted intercept.
    variance = 0. if np.all(y == y[0]) else float(y.var(ddof=1))
    ratio = float(adjusted.var(ddof=1)/variance) if variance > 0 else None
    if not np.isfinite(beta).all() or not np.isfinite(adjusted).all():
        ratio = None
    if ratio is not None and not np.isfinite(ratio):
        ratio = None
    return dict(ratio=ratio, beta=beta, adjusted=adjusted)


def fixtures():
    assert allocation(2, {'a':3,'b':3,'c':3}) == {'a':1,'b':1,'c':0}
    assert allocation(0, {'a':2,'b':1}) == {'a':0,'b':0}
    # All within-stratum permutations, including multiplicities, retain the
    # uniform nested-draw law. Includes unequal low/high and zero quotas.
    groups = [[.3, 1.1, 4.7], [2., 8.], [3., 6.]]
    quota_cases = [([1,2,0], [2,0,1]), ([0,1,2], [2,1,0])]
    checks = []
    for ql, qh in quota_cases:
        assert sum(ql) == sum(qh) == 3
        expectation = sum((l-h)*np.mean(v) for l,h,v in zip(ql,qh,groups))/3
        values, centered = [], []
        for permutations in itertools.product(*(list(itertools.permutations(v)) for v in groups)):
            raw = sum(sum(v[:l])-sum(v[:h]) for v,l,h in zip(permutations,ql,qh))/3
            stable = sum(sum(np.asarray(v[:l])-np.mean(g))-sum(np.asarray(v[:h])-np.mean(g))
                         for v,l,h,g in zip(permutations,ql,qh,groups))/3
            np.testing.assert_allclose(raw-expectation, stable, atol=1e-14, rtol=1e-12)
            values.append(raw); centered.append(stable)
        np.testing.assert_allclose(np.mean(values), expectation, atol=1e-14)
        np.testing.assert_allclose(np.mean(centered), 0., atol=1e-14)
        checks.append(dict(permutations=len(values),expectation=float(expectation)))
    z = np.array([-3.,-1.,0.,2.,5.]); y = 4.+2.*z
    c = crossfit(y,z)
    np.testing.assert_allclose(c['beta'],2.,atol=1e-14)
    np.testing.assert_allclose(c['adjusted'],4.,atol=1e-14)
    assert c['ratio'] < 1e-25
    constant = crossfit(y, np.zeros(len(y)))
    assert constant['ratio'] == 1. and np.all(constant['beta'] == 0)
    assert crossfit(np.ones(5), z)['ratio'] is None
    for n in [39,40]:
        varying = np.arange(n,dtype=float)
        constant = np.full(n,.1)
        assert coefficient(varying,constant) == 0.
        check = crossfit(varying,constant)
        assert check['ratio'] == 1. and np.all(check['beta'] == 0.)
        assert crossfit(constant,varying)['ratio'] is None
    return dict(status='PASS',nested_expectation_checks=checks,
                coefficient_checks=['known linear relation','zero control','zero outcome variance',
                                    'constant 0.1 at lengths39 and40'])


def main():
    import pandas as pd
    from scipy import sparse
    assert Path.cwd().resolve() == ROOT
    assert not (OUT/'CONTROL_SCREEN_START.json').exists()
    pilot = read(OUT/'PILOT_INDEPENDENT_AUDIT.json')
    assert pilot['status'] == 'PASS' and pilot['gate_passed'] is False
    lock = read(OLD/'LOCK.json')
    paths = [OUT/'CONTROL_SCREEN_SPEC.md',Path(__file__),OLD/'LOCK.json',
             OLD/'analysis/RESULTS.json',ROOT/'scripts/study_core.py',
             ROOT/'data/raw/hca_observations.csv.gz']
    for f in range(3):
        folder = ROOT/f'data/processed/fold_{f}'
        paths += [folder/name for name in ['manifest.json','partitions.npz','expression_log1p.npz']]
        paths += [OLD/f'samples/f{f}_s{s}.npz' for s in range(10000,10040)]
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in paths}
    for path,digest in hashes.items():
        if path in lock['hashes']:
            assert digest == lock['hashes'][path]
        if '/samples/' in path:
            assert digest == lock['sample_hashes'][path]
    assert sha(OLD/'analysis/RESULTS.json') == '424035c083b5677681dcaf4e01ae09439b24b4097d9c7b85a1e77d60c9847cd0'
    test = fixtures()
    save('CONTROL_SCREEN_START.json',dict(utc=datetime.now(timezone.utc).isoformat(),
         source_hashes=hashes,fixtures=test,new_fits=0))
    started = time.monotonic()
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    assert obs.index.is_unique
    donors, labels = obs.donor_id.astype(str).to_numpy(), obs.AuthorCellType.astype(str).to_numpy()
    original = {(r['fold'],r['seed'],r['condition']):r
                for r in read(OLD/'analysis/RESULTS.json')['records']}
    rows, accounting = [], []
    for f in range(3):
        folder = ROOT/f'data/processed/fold_{f}'
        parts = np.load(folder/'partitions.npz')
        train = parts['train']; forbidden = np.concatenate([parts[k] for k in ['probe','validation','test']])
        assert not np.intersect1d(train,forbidden).size
        meta = read(folder/'manifest.json'); panel = meta['panel_local']['cDC2']
        assert len(panel) == len(set(panel)) == 20
        x = sparse.load_npz(folder/'expression_log1p.npz')
        assert x.shape == (len(obs),2000)
        expression = x[train][:,panel].toarray().astype(np.float64)
        h = np.full(len(obs),np.nan); h[train] = np.square(expression).mean(axis=1)
        assert np.isfinite(h[train]).all()
        groups = {}
        for row in train:
            groups.setdefault((donors[row],labels[row]),[]).append(int(row))
        capacity = {k:len(v) for k,v in groups.items()}
        pos = {k:v for k,v in capacity.items() if k[1]=='cDC2'}
        neg = {k:v for k,v in capacity.items() if k[1]!='cDC2'}
        hp = allocation(1000,pos); lp = allocation(100,hp)
        ln = allocation(19900,neg); hn = allocation(19000,ln)
        quotas = {'low':lp|ln,'high':hp|hn}
        centered = np.full(len(obs),np.nan); means = {}
        for k,members in sorted(groups.items()):
            means[k] = float(h[members].mean())
            centered[members] = h[members]-means[k]
            accounting.append(dict(fold=f,donor=k[0],label=k[1],capacity=capacity[k],
                low_quota=quotas['low'][k],high_quota=quotas['high'][k],mean_h=means[k]))
        expected = sum((quotas['low'][k]-quotas['high'][k])*means[k] for k in groups)/20000
        for s in range(10000,10040):
            sampled = np.load(OLD/f'samples/f{f}_s{s}.npz')
            for c in ['low','high']:
                indices = sampled[c]
                assert len(indices) == len(set(indices)) == 20000
                assert not np.intersect1d(indices,forbidden).size and np.isin(indices,train).all()
                counts = Counter((donors[i],labels[i]) for i in indices)
                assert all(counts[k] == q for k,q in quotas[c].items())
                assert set(counts) <= set(quotas[c])
            direct = float(h[sampled['low']].mean()-h[sampled['high']].mean()-expected)
            stable = float((centered[sampled['low']].sum()-centered[sampled['high']].sum())/20000)
            np.testing.assert_allclose(direct,stable,atol=1e-11,rtol=1e-10)
            y = original[f,s,'low']['geometry']['A']-original[f,s,'high']['geometry']['A']
            rows.append(dict(fold=f,seed=s,Y=float(y),Z=stable,direct_Z=direct,
                exact_expected_raw_contrast=float(expected)))
    assert len(rows) == 120
    seed_rows = []
    for s in range(10000,10040):
        selected = [r for r in rows if r['seed']==s]
        assert sorted(r['fold'] for r in selected)==[0,1,2]
        seed_rows.append(dict(seed=s,Y=float(np.mean([r['Y'] for r in selected])),
                             Z=float(np.mean([r['Z'] for r in selected]))))
    Y = np.array([r['Y'] for r in seed_rows]); Z = np.array([r['Z'] for r in seed_rows])
    np.testing.assert_allclose(Y.std(ddof=1),.00037432794554982245,atol=1e-13)
    full = crossfit(Y,Z)
    deleted = [crossfit(np.delete(Y,j),np.delete(Z,j))['ratio'] for j in range(40)]
    evaluable = full['ratio'] is not None and all(r is not None for r in deleted)
    passed = bool(evaluable and full['ratio'] <= .5 and all(r<1 for r in deleted))
    correlation = float(np.corrcoef(Y,Z)[0,1]) if Z.var()>0 and Y.var()>0 else None
    if correlation is not None and not np.isfinite(correlation):
        correlation = None
    adjusted_sd = float(full['adjusted'].std(ddof=1))
    if not np.isfinite(adjusted_sd):
        adjusted_sd = None
    development_beta = coefficient(Y,Z)
    if not np.isfinite(development_beta):
        development_beta = None
    result = dict(status='complete',scope='historical development only; no H1 inference',
        source_hashes=hashes,new_fits=0,seed_units=40,rows=rows,seed_rows=seed_rows,
        quota_accounting=accounting,original_SD=float(Y.std(ddof=1)),
        adjusted_SD=adjusted_sd,variance_ratio=full['ratio'],
        deleted_seed_ratios=deleted,loo_coefficients=[float(b) if np.isfinite(b) else None for b in full['beta']],
        all_development_coefficient=development_beta,correlation=correlation,
        gate_evaluable=evaluable,gate_passed=passed,fixtures=test,
        max_direct_stable_difference=max(abs(r['Z']-r['direct_Z']) for r in rows),
        seconds=time.monotonic()-started)
    assert all(sha(ROOT/p)==v for p,v in hashes.items())
    save('CONTROL_SCREEN_RESULTS.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in
        ['rows','seed_rows','quota_accounting','source_hashes','loo_coefficients','deleted_seed_ratios']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--test',action='store_true')
    if parser.parse_args().test:
        print(json.dumps(fixtures()))
    else:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            main()
