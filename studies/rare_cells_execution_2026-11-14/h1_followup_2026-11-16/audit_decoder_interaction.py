"""Independent CSV-based audit; no producer imports, no model fitting."""
import argparse
import csv
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

MODELS = ('linear', 'relu')
CONDITIONS = ('high', 'low')
MODES = ('full', 'context')
METRICS = ('mse', 'skill', 'variation_gain_normalized', 'bias_squared_normalized')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-10, atol=2e-12)


def interval(values):
    x = np.asarray(values, dtype=float)
    assert x.shape == (5,) and np.isfinite(x).all()
    mean = float(np.mean(x))
    sd = float(np.sqrt(np.sum((x-mean)**2)/4))
    half = float(t.isf(.025, 4)*sd/np.sqrt(5))
    return dict(n=5, mean=mean, sd=sd, lower=mean-half, upper=mean+half,
                values=x.tolist())


def selected(row):
    return (row['encoder'] in MODELS and row['condition'] in CONDITIONS
            and int(row['epoch']) == 400)


def values(row):
    ref = float(row['reference_mse'])
    assert np.isfinite(ref) and ref > 0
    result = (float(row['mse']), 1-float(row['mse'])/ref,
              float(row['variation_gain'])/ref,
              float(row['bias_squared'])/ref)
    assert np.isfinite(result).all()
    return dict(zip(METRICS, result))


def unique_insert(mapping, key, value):
    assert key not in mapping, ('duplicate', key)
    mapping[key] = value


def reconstruct(score_rows, geometry_rows, panels, donor_folds):
    """Return independently computed scalar cells and paired seed arrays."""
    scores, refs = {}, {}
    for r in score_rows:
        if not selected(r) or r['readout_set'] != 'reserved' or r['mode'] not in MODES:
            continue
        f, s, d, g = int(r['fold']), int(r['seed']), r['donor'], r['gene']
        assert s in range(5) and donor_folds[d] == f and g in panels[f]
        k = (s, r['encoder'], r['condition'], r['mode'], d, g)
        unique_insert(scores, k, values(r))
        rk = (s, d, g)
        rv = (float(r['reference_mse']), int(r['n']), int(r['n_positive']), int(r['n_zero']),
              float(r['fit_mean']))
        assert rv[1] > 0 and rv[2]+rv[3] == rv[1]
        if rk in refs:
            close(rv, refs[rk])
        else:
            refs[rk] = rv
    expected = {(s, m, c, mode, d, g)
                for s, m, c, mode, d in itertools.product(range(5), MODELS, CONDITIONS, MODES, donor_folds)
                for g in panels[donor_folds[d]]}
    assert set(scores) == expected, ('score coverage', len(scores), len(expected))
    # Test counts are common across seeds; training-mean references may change
    # with the seed's sampled low-condition reference cells.
    for d in donor_folds:
        for g in panels[donor_folds[d]]:
            for s in range(1, 5):
                close(refs[s, d, g][1:4], refs[0, d, g][1:4])
    geometry = {}
    for r in geometry_rows:
        if not selected(r):
            continue
        f, s, g = int(r['fold']), int(r['seed']), r['gene']
        assert f in panels and s in range(5) and g in panels[f]
        vals = [float(r['D']), float(r['leverage'])]
        assert np.isfinite(vals).all()
        close(vals[0], vals[1]*float(r['spectral_factor']))
        unique_insert(geometry, (s, r['encoder'], r['condition'], f, g), vals)
    expected_g = {(s,m,c,f,g) for s,m,c,f in itertools.product(range(5),MODELS,CONDITIONS,panels)
                  for g in panels[f]}
    assert set(geometry) == expected_g
    cells, donor_cells = {}, {}
    for s,m,c,mode,metric in itertools.product(range(5),MODELS,CONDITIONS,MODES,METRICS):
        donor_means = []
        for d in sorted(donor_folds):
            x = np.mean([scores[s,m,c,mode,d,g][metric] for g in panels[donor_folds[d]]])
            donor_cells[s,m,c,mode,metric,d] = float(x)
            donor_means.append(x)
        cells['function',mode,metric,m,c,s] = float(np.mean(donor_means))
    for s,m,c in itertools.product(range(5),MODELS,CONDITIONS):
        for index, metric in enumerate(('D','leverage')):
            fold_means = [np.mean([geometry[s,m,c,f,g][index] for g in panels[f]]) for f in sorted(panels)]
            cells['geometry','',metric,m,c,s] = float(np.mean(fold_means))
    return cells, donor_cells, len(scores), len(geometry)


def contrasts(cells):
    result = {}
    axes = sorted({k[:3] for k in cells})
    for domain, mode, metric in axes:
        get = lambda m,c: np.array([cells[domain,mode,metric,m,c,s] for s in range(5)])
        for m,c in itertools.product(MODELS, CONDITIONS):
            result[domain,mode,metric,'level',m,c] = interval(get(m,c))
        for m in MODELS:
            result[domain,mode,metric,'rarity',m,''] = interval(get(m,'low')-get(m,'high'))
        result[domain,mode,metric,'interaction','',''] = interval(
            get('relu','low')-get('relu','high')-get('linear','low')+get('linear','high'))
    return result


def tests():
    # Two donors in fold zero, one in each other fold: deliberately unequal n.
    panels = {f: ['g'] for f in range(3)}
    donors = {'a':0,'b':0,'c':1,'d':2}
    rows, geometry = [], []
    for s,m,c,mode,d in itertools.product(range(5),MODELS,CONDITIONS,MODES,donors):
        base = {'a':1.,'b':3.,'c':5.,'d':7.}[d]
        # Linear rarity=1, ReLU rarity=3: exact MSE interaction=2.
        mse = base+(1 if m=='linear' else 3)*(c=='low')
        rows.append(dict(seed=s,fold=donors[d],encoder=m,condition=c,mode=mode,
            donor=d,gene='g',epoch=400,readout_set='reserved',reference_mse=20,
            n=100 if d=='a' else 10,n_positive=0,n_zero=100 if d=='a' else 10,
            mse=mse,variation_gain=0,bias_squared=0,fit_mean=2))
    for s,m,c,f in itertools.product(range(5),MODELS,CONDITIONS,panels):
        geometry.append(dict(seed=s,fold=f,encoder=m,condition=c,epoch=400,
            gene='g',D=.1,leverage=.2,spectral_factor=.5))
    cells, _, _, _ = reconstruct(rows, geometry, panels, donors)
    close(cells['function','full','mse','linear','high',0],4)
    result = contrasts(cells)
    close(result['function','full','mse','interaction','','']['values'],[2]*5)
    close(result['geometry','','D','interaction','','']['values'],[0]*5)
    equal = [dict(x) for x in rows]
    for r in equal:
        if r['encoder']=='relu' and r['condition']=='low':
            r['mse'] -= 2
    eqcells,_,_,_ = reconstruct(equal,geometry,panels,donors)
    close(contrasts(eqcells)['function','full','mse','interaction','','']['values'],[0]*5)
    for changed in [rows+[rows[0]],rows[1:]]:
        try:
            reconstruct(changed,geometry,panels,donors)
        except AssertionError:
            pass
        else:
            raise AssertionError('malformed fixture accepted')
    bad = [dict(x) for x in rows]
    bad[1]['reference_mse'] = 21
    try:
        reconstruct(bad,geometry,panels,donors)
    except AssertionError:
        pass
    else:
        raise AssertionError('reference mismatch accepted')
    close(interval([1,2,3,4,5])['mean'],3)
    print(json.dumps({'status':'PASS','fixtures':7,'real_data_read':False}))


QUANTITIES = ('linear_high','linear_low','relu_high','relu_low',
              'linear_low_minus_high','relu_low_minus_high','interaction')


def seven(get):
    lh,ll,rh,rl = (get(m,c) for m,c in itertools.product(MODELS, CONDITIONS))
    return dict(zip(QUANTITIES,(lh,ll,rh,rl,ll-lh,rl-rh,rl-rh-ll+lh)))


def run(root):
    out = root/'h1_followup_2026-11-16/decoder_interaction'
    target = out/'INDEPENDENT_AUDIT.json'
    assert not target.exists(), 'Preserve prior audit'
    read_json = lambda p: json.loads(p.read_text())
    result = read_json(out/'RESULTS.json')
    start = read_json(out/'START.json')
    assert result['status'] == 'complete'
    assert result['input_hashes'] == start['input_hashes']
    inventory = dict(result['input_hashes'])
    for p,h in inventory.items():
        assert digest(root/p) == h, p
    base = root/'mechanism_v5/readouts'
    receipt = read_json(base/'summary/SUMMARY.json')
    for p,h in receipt['input_hashes'].items():
        assert digest(root/p) == h, p
    # Anchor data metadata and identities in the original readout completion receipt.
    original = read_json(base/'SUMMARY.json')
    panels, donor_folds = {}, {}
    for f in range(3):
        path = root/f'data/processed/fold_{f}/manifest.json'
        assert digest(path) == original['input_hashes'][str(path.relative_to(root))]
        manifest = read_json(path)
        genes_path = path.with_name('genes.csv')
        assert digest(genes_path) == original['input_hashes'][str(genes_path.relative_to(root))]
        genes = read_csv(genes_path)
        panels[f] = [genes[int(i)]['gene_symbols'] for i in manifest['panel_local']['cDC2']]
        assert len(panels[f]) == len(set(panels[f])) == 20
        for donor in manifest['test_donors']:
            unique_insert(donor_folds,donor,f)
    assert len(donor_folds) == 8
    cells, donors, nscore, ngeometry = reconstruct(
        read_csv(base/'scores.csv'), read_csv(base/'marker_geometry.csv'), panels, donor_folds)
    assert nscore == 6400 and ngeometry == 1200
    # Reproduce the previously archived PANEL summaries before examining interactions.
    old_checks = 0
    for r in read_csv(base/'summary/seed_metrics.csv'):
        if selected(r) and r['readout_set']=='reserved' and r['mode'] in MODES and r['gene']=='PANEL':
            for metric in METRICS:
                close(cells['function',r['mode'],metric,r['encoder'],r['condition'],int(r['seed'])],float(r[metric]))
                old_checks += 1
    for r in read_csv(base/'summary/geometry_seed_metrics.csv'):
        if selected(r) and r['gene']=='PANEL':
            for metric in ('D','leverage'):
                close(cells['geometry','',metric,r['encoder'],r['condition'],int(r['seed'])],float(r[metric]))
                old_checks += 1
    assert old_checks == 200
    expected_seeds = {}
    for kind,mode,metric in sorted({k[:3] for k in cells}):
        for s in range(5):
            expected_seeds[kind,mode or 'na',metric,s] = seven(lambda m,c: cells[kind,mode,metric,m,c,s])
    observed = {}
    for r in result['seed_metrics']:
        key = (r['kind'],r['mode'],r['metric'],int(r['seed']))
        unique_insert(observed,key,r)
    assert set(observed) == set(expected_seeds)
    for key, expected in expected_seeds.items():
        for quantity,x in expected.items():
            close(x,observed[key][quantity])
    expected_summary = {}
    for kind,mode,metric,_ in expected_seeds:
        for q in QUANTITIES:
            expected_summary[kind,mode,metric,q] = interval([
                expected_seeds[kind,mode,metric,s][q] for s in range(5)])
    seen = set()
    for r in result['summaries']:
        key = (r['kind'],r['mode'],r['metric'],r['quantity'])
        assert key not in seen
        seen.add(key)
        assert r['n'] == 5
        for stat in ('mean','sd','lower','upper','values'):
            close(r[stat],expected_summary[key][stat])
    assert seen == set(expected_summary)
    seen = set()
    for r in result['donor_interactions']:
        d,s,mode,metric = r['donor'],int(r['seed']),r['mode'],r['metric']
        key = (d,s,mode,metric)
        assert key not in seen and int(r['fold']) == donor_folds[d]
        seen.add(key)
        expected = seven(lambda m,c: donors[s,m,c,mode,metric,d])
        for q,x in expected.items():
            close(r[q],x)
    assert seen == set(itertools.product(donor_folds,range(5),MODES,METRICS))
    # All source digests must still match after the calculation.
    for p,h in inventory.items():
        assert digest(root/p) == h
    audit = dict(status='PASS',new_fits=0,raw_function_rows=nscore,
        raw_geometry_rows=ngeometry,archived_scalar_checks=old_checks,
        seed_rows=len(expected_seeds),summary_intervals=len(expected_summary),
        donor_rows=len(seen),input_hashes=inventory,
        result_sha256=digest(out/'RESULTS.json'),script_sha256=digest(Path(__file__)),
        scope='Independent CSV aggregation/paired intervals; model replay is a separate required receipt')
    with target.open('x') as handle:
        json.dump(audit,handle,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in audit.items() if k!='input_hashes'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--root',type=Path)
    args = parser.parse_args()
    if args.test:
        tests()
    else:
        assert args.root is not None
        run(args.root.resolve())
