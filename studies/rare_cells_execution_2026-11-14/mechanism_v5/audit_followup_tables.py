"""Independent CSV/NumPy/SciPy audit; imports no study producer functions."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPORT = {}
MAX_ERROR = 0.0


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def key(row, columns):
    return tuple(row[c] for c in columns)


def number(value):
    return float(value) if value != '' else np.nan


def vector(row, metrics):
    return np.array([number(row[m]) for m in metrics])


def check(actual, expected, label):
    global MAX_ERROR
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-9,
                               equal_nan=True, err_msg=label)
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.any():
        MAX_ERROR = max(MAX_ERROR, float(np.max(np.abs(a-b)[finite])))


def average(values):
    a = np.asarray(values, float)
    count = np.isfinite(a).sum(0)
    return np.divide(np.nansum(a, axis=0), count,
                     out=np.full(a.shape[1:], np.nan), where=count > 0)


def interval(values):
    a = np.asarray(values, float)
    count = int(np.isfinite(a).sum())
    if len(a) != 5 or count != 5:
        return [np.nan, np.nan, np.nan, count]
    center = a.mean()
    margin = t.ppf(.975, 4) * a.std(ddof=1) / np.sqrt(5)
    return [center, center-margin, center+margin, 5]


def aggregate(rows, keys, metrics, unit):
    individual, grouped = defaultdict(list), defaultdict(list)
    for row in rows:
        k, value = key(row, keys), vector(row, metrics)
        individual[k+(row['gene'],)].append(value)
        grouped[k+(row[unit], 'PANEL')].append(value)
        if row['gene'] not in {'CD1C', 'CLEC10A'}:
            grouped[k+(row[unit], 'OTHER_MARKERS')].append(value)
    for k, values in grouped.items():
        individual[k[:-2]+(k[-1],)].append(average(values))
    return {k: average(values) for k, values in individual.items()}


def compare_table(path, expected, columns, metrics):
    rows = read(path)
    actual = {key(row, columns): vector(row, metrics) for row in rows}
    assert len(actual) == len(rows) and set(actual) == set(expected), str(path)
    for k, value in expected.items():
        check(actual[k], value, str(path)+str(k))
    REPORT[str(path.relative_to(HERE))] = {'rows_checked': len(rows)}


FACTORS = {
    'marker_at_c0': {(1, 0): 1, (0, 0): -1},
    'marker_at_c1': {(1, 1): 1, (0, 1): -1},
    'other_at_m0': {(0, 1): 1, (0, 0): -1},
    'other_at_m1': {(1, 1): 1, (1, 0): -1},
    'whole_minus_uniform': {(1, 1): 1, (0, 0): -1},
    'marker_minus_other': {(1, 0): 1, (0, 1): -1},
    'interaction': {(1, 1): 1, (1, 0): -1, (0, 1): -1, (0, 0): 1},
}


def factorial_intervals(path, seeds, extra, metrics):
    groups = {k[3:] for k in seeds}
    expected = {}
    for group in groups:
        for j, metric in enumerate(metrics):
            for contrast, coefficients in FACTORS.items():
                values = [sum(coef*seeds[(str(seed), str(m), str(c))+group][j]
                              for (m, c), coef in coefficients.items())
                          for seed in range(5)]
                expected[group+(metric, contrast)] = interval(values)
    compare_table(path, expected, extra+['metric', 'contrast'],
                  ['mean', 'low', 'high', 'n'])


def levels(path, seeds, extra, metrics):
    expected = {}
    for group in {k[1:] for k in seeds}:
        for j, metric in enumerate(metrics):
            expected[group+(metric,)] = interval(
                [seeds[(str(seed),)+group][j] for seed in range(5)])
    compare_table(path, expected, extra+['metric'], ['mean', 'low', 'high', 'n'])


def check_factorial_coverage(rows, extra):
    groups = defaultdict(set)
    for row in rows:
        groups[key(row, ['fold', 'seed', 'm', 'c'])].add(key(row, extra))
    assert len(groups) == 60
    for fold in range(3):
        baseline = groups[(str(fold), '0', '0', '0')]
        for seed in range(5):
            for m, c in [(0, 0), (1, 0), (0, 1), (1, 1)]:
                assert groups[(str(fold), str(seed), str(m), str(c))] == baseline
    assert sum(map(len, groups.values())) == len(rows)


def run_output():
    folder, summary = HERE/'output_scores', HERE/'output_scores/summary'
    all_seeds = {}
    for name in ['scores', 'decoder']:
        rows = read(folder/f'{name}.csv')
        extra = ['readout_set', 'mode'] if name == 'scores' else ['population']
        keys = ['seed', 'm', 'c']+extra
        check_factorial_coverage(rows, extra+['donor', 'gene'])
        metrics = ['mse', 'reference_mse', 'skill', 'bias_squared', 'positive_mse',
                   'zero_mse', 'variation_gain', 'amplitude', 'zero_penalty', 'separation']
        metrics += [m+'_normalized' for m in
                    ['bias_squared', 'variation_gain', 'amplitude', 'zero_penalty', 'separation']]
        supports, references, variances = defaultdict(set), defaultdict(list), defaultdict(list)
        for row in rows:
            ref = float(row['reference_mse'])
            assert ref > 0
            row['skill'] = 1-float(row['mse'])/ref
            for m in ['bias_squared', 'variation_gain', 'amplitude', 'zero_penalty', 'separation']:
                row[m+'_normalized'] = float(row[m])/ref
            n, positive, zero = (int(row[m]) for m in ['n', 'n_positive', 'n_zero'])
            assert n == positive+zero
            reconstructed = sum(count*number(row[m]) for count, m in
                                [(positive, 'positive_mse'), (zero, 'zero_mse')] if count)/n
            check(reconstructed, float(row['mse']), 'stratified MSE identity')
            check(float(row['variation_gain']), sum(float(row[m]) for m in
                  ['amplitude', 'zero_penalty', 'separation']), 'component identity')
            support_key = key(row, ['seed']+extra+['donor', 'gene'])
            supports[support_key].add((n, positive, zero))
            references[support_key].append(ref)
            variances[key(row, (['population'] if name == 'decoder' else [])+['donor', 'gene'])].append(
                float(row['mse'])+float(row['variation_gain'])-float(row['bias_squared']))
        assert all(len(s) == 1 for s in supports.values())
        for values in list(references.values())+list(variances.values()):
            check(values, np.repeat(values[0], len(values)), 'unchanged target/reference')
        support_rows = read(summary/f'{name}_support.csv')
        support_columns = keys+['donor', 'gene', 'n', 'n_positive', 'n_zero']
        assert {key(row, support_columns) for row in support_rows} == {
            key(row, support_columns) for row in rows}
        seeds = aggregate(rows, keys, metrics, 'donor')
        all_seeds[name] = seeds, metrics
        compare_table(summary/f'{name}_seed_metrics.csv', seeds, keys+['gene'], metrics)
        selected = {k: v for k, v in seeds.items() if k[-1] in {'PANEL','OTHER_MARKERS','CD1C','CLEC10A'}}
        factorial_intervals(summary/f'{name}_contrasts.csv', selected, extra+['gene'], metrics)
        levels(summary/f'{name}_levels.csv', selected, ['m','c']+extra+['gene'], metrics)
        REPORT[name+'_raw'] = {'rows': len(rows), 'unique_fits': 60,
            'undefined_positive_mse': sum(row['positive_mse'] == '' for row in rows),
            'undefined_zero_mse': sum(row['zero_mse'] == '' for row in rows)}
    scores, sm = all_seeds['scores']
    interactions = {}
    for k in scores:
        if k[4] != 'full' or k[-1] not in {'PANEL','OTHER_MARKERS','CD1C','CLEC10A'}:
            continue
        context = k[:4]+('context',)+k[5:]
        interactions[k[:4]+k[5:]] = np.array([
            scores[k][sm.index(m)]-scores[context][sm.index(m)]
            for m in ['skill','variation_gain_normalized']])
    factorial_intervals(summary/'accessibility_interactions.csv', interactions,
        ['readout_set','gene'], ['skill_full_minus_context','variation_gain_normalized_full_minus_context'])
    geometry = read(folder/'marker_geometry.csv')
    check_factorial_coverage(geometry, ['gene'])
    for row in geometry:
        d, p, r = vector(row, ['D','leverage','spectral_factor'])
        assert 0 <= d <= p+1e-12 and 0 <= r <= 1+1e-10
        check(d, p*r, 'geometry product')
    gm = ['D','leverage','spectral_factor']
    gs = aggregate(geometry, ['seed','m','c'], gm, 'fold')
    compare_table(summary/'geometry_seed_metrics.csv', gs, ['seed','m','c','gene'], gm)
    factorial_intervals(summary/'geometry_contrasts.csv', gs, ['gene'], gm)
    complement = read(folder/'complement.csv')
    check_factorial_coverage(complement, ['donor','population'])
    support = read(folder/'population_support.csv')
    support_map = {key(row, ['fold','donor','population']): int(row['n']) for row in support}
    assert len(support_map) == len(support) == 24
    for row in complement:
        assert int(row['n']) == support_map[key(row, ['fold','donor','population'])]
    REPORT['population_support_rows'] = len(support)
    groups = defaultdict(list)
    cm = ['mse','reference_mse','skill']
    for row in complement:
        assert float(row['reference_mse']) > 0
        row['skill'] = 1-float(row['mse'])/float(row['reference_mse'])
        groups[key(row, ['seed','m','c','population'])].append(vector(row, cm))
    cs = {k: average(v) for k, v in groups.items()}
    compare_table(summary/'complement_seed_metrics.csv', cs, ['seed','m','c','population'], cm)
    factorial_intervals(summary/'complement_contrasts.csv', cs, ['population'], cm)
    REPORT['geometry_raw_rows'] = len(geometry)
    REPORT['complement_raw_rows'] = len(complement)
    return all_seeds


def run_panel(output_seeds):
    folder = HERE/'panel_context'
    keys = ['seed','encoder','condition','epoch','readout_set','mode','gene']
    metrics = ['skill','variation_skill','mse','bias_squared']
    rows = read(folder/'seed_metrics.csv')
    seeds = {key(row, keys): vector(row, metrics) for row in rows}
    assert len(seeds) == len(rows)
    if (folder/'scores.csv').exists():
        raw = read(folder/'scores.csv')
        assert len(raw) == 51200
        units = defaultdict(set)
        for row in raw:
            units[key(row, ['fold','seed','encoder','condition','epoch'])].add(
                key(row, ['readout_set','mode','donor','gene']))
        assert len(units) == 120 and sum(map(len,units.values())) == len(raw)
        for fold in range(3):
            patterns = [v for k,v in units.items() if k[0] == str(fold)]
            assert all(v == patterns[0] for v in patterns)
            assert len({v[-1] for v in patterns[0]}) == 20
            assert len({v[-2] for v in patterns[0]}) == [3,2,3][fold]
        raw_keys = ['seed','encoder','condition','epoch','readout_set','mode','donor','gene']
        original = {key(row, raw_keys):row for row in read(HERE/'readouts/scores.csv')}
        fresh = {key(row, ['seed','m','c','readout_set','mode','donor','gene']):row
                 for row in read(HERE/'output_scores/scores.csv')}
        reproduced = 0
        reproduction_metrics = ['mse','reference_mse','bias_squared','positive_mse',
                                'variation_gain','amplitude','zero_penalty','separation']
        for row in raw:
            if row['mode'] not in {'full','all_context'}:
                continue
            mapped = dict(row, mode='context' if row['mode']=='all_context' else 'full')
            if row['encoder'] == 'factorial':
                mapped.update(m=row['condition'][1],c=row['condition'][4])
                old = fresh[key(mapped,['seed','m','c','readout_set','mode','donor','gene'])]
            else:
                old = original[key(mapped,raw_keys)]
            check(vector(row,reproduction_metrics), vector(old,reproduction_metrics),
                  'independent raw canonical reproduction')
            reproduced += 1
        assert reproduced == 25600
        REPORT['panel_canonical_raw_rows_reproduced'] = reproduced
        for row in raw:
            row['skill'] = 1-float(row['mse'])/float(row['reference_mse'])
            row['variation_skill'] = float(row['variation_gain'])/float(row['reference_mse'])
        expected = aggregate(raw, keys[:-1], metrics, 'donor')
        compare_table(folder/'seed_metrics.csv', expected, keys, metrics)
        REPORT['panel_raw_rows'] = len(raw)
    else:
        REPORT['panel_raw_scope_limit'] = 'scores.csv unavailable; no raw-donor aggregation check'
    selected = {k:v for k,v in seeds.items() if k[-1] in {'PANEL','OTHER_MARKERS','CD1C','CLEC10A'}}
    levels(folder/'levels.csv', selected, keys[1:], metrics)
    expected = {}
    for enc, epoch, rs, mode, gene in {(k[1],k[3],k[4],k[5],k[6]) for k in selected}:
        effects = {'weighted minus low': {'weighted':1,'low':-1}} if enc != 'factorial' else {
            'whole minus uniform': {'m1_c1':1,'m0_c0':-1},
            'marker_at_c0': {'m1_c0':1,'m0_c0':-1},
            'other_at_m0': {'m0_c1':1,'m0_c0':-1},
            'interaction': {'m1_c1':1,'m1_c0':-1,'m0_c1':-1,'m0_c0':1}}
        for j, metric in enumerate(metrics):
            for contrast, weights in effects.items():
                values = [sum(weight*selected[(str(seed),enc,c,epoch,rs,mode,gene)][j]
                              for c,weight in weights.items()) for seed in range(5)]
                expected[(enc,epoch,rs,mode,gene,metric,contrast,'')] = interval(values)
    for enc, cond, epoch, rs, gene in {(k[1],k[2],k[3],k[4],k[6]) for k in selected}:
        for first, second in [('panel_peers','outside_panel'),('all_context','panel_peers'),('all_context','outside_panel')]:
            for j, metric in enumerate(metrics):
                values = [selected[(str(seed),enc,cond,epoch,rs,first,gene)][j]-
                          selected[(str(seed),enc,cond,epoch,rs,second,gene)][j] for seed in range(5)]
                expected[(enc,epoch,rs,'',gene,metric,first+' minus '+second,cond)] = interval(values)
    compare_table(folder/'contrasts.csv', expected,
        ['encoder','epoch','readout_set','mode','gene','metric','contrast','condition'], ['mean','low','high','n'])
    old_rows = read(HERE/'readouts/summary/seed_metrics.csv')
    old_metrics = ['skill','variation_gain_normalized','mse','bias_squared']
    old = {key(row, keys):vector(row, old_metrics) for row in old_rows}
    new, nm = output_seeds['scores']
    matched = 0
    for k, value in seeds.items():
        seed,enc,cond,epoch,rs,mode,gene = k
        if mode not in {'full','all_context'}:
            continue
        cmode = 'full' if mode == 'full' else 'context'
        if enc == 'factorial':
            m,c = cond[1],cond[4]
            reference = new[(seed,m,c,rs,cmode,gene)]
            reference = np.array([reference[nm.index(metric)] for metric in old_metrics])
        else:
            reference = old[(seed,enc,cond,epoch,rs,cmode,gene)]
        check(value, reference, 'canonical panel seed reproduction')
        matched += 1
    REPORT['panel_canonical_seed_rows_reproduced'] = matched


def verify_hashes():
    verified, unavailable = [], []
    for relative in ['output_scores/SUMMARY.json','output_scores/summary/SUMMARY.json']:
        path = HERE/relative
        receipt = json.loads(path.read_text())
        for p,h in receipt.get('output_hashes', {}).items():
            source = path.parent/p
            if source.exists():
                assert hashlib.sha256(source.read_bytes()).hexdigest() == h, str(source)
                verified.append(str(source.relative_to(ROOT)))
            else: unavailable.append(str(source))
        if 'summary/' in relative:
            for p,h in receipt.get('input_hashes', {}).items():
                source = ROOT/p
                if source.exists():
                    assert hashlib.sha256(source.read_bytes()).hexdigest() == h, str(source)
                    verified.append(p)
                else: unavailable.append(p)
    REPORT['verified_local_hashes'] = sorted(set(verified))
    REPORT['unavailable_hashed_inputs'] = sorted(set(unavailable))


if __name__ == '__main__':
    run_panel(run_output())
    verify_hashes()
    REPORT['status'] = 'PASS'
    REPORT['max_absolute_discrepancy'] = MAX_ERROR
    REPORT['scope'] = 'CSV/NumPy/SciPy only; no producer functions, model fits, raw-expression or coefficient replay.'
    print(json.dumps(REPORT, indent=2))
