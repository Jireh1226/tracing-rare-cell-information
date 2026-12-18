"""No-fit archived decoder-by-rarity interaction; csv/numpy/scipy only."""
import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

FUNCTION = ['mse', 'skill', 'variation_gain_normalized', 'bias_squared_normalized']
GEOMETRY = ['D', 'leverage']
QUANTITIES = ['linear_high', 'linear_low', 'relu_high', 'relu_low',
              'linear_low_minus_high', 'relu_low_minus_high', 'interaction']
SEEDS = list(range(5))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='') as stream:
        yield from csv.DictReader(stream)


def chosen(row, function=False):
    return (row['encoder'] in ['linear', 'relu'] and row['condition'] in ['high', 'low']
            and int(row['epoch']) == 400 and
            (not function or (row['readout_set'] == 'reserved' and row['mode'] in ['full', 'context'])))


def convert(row, function=False):
    out = dict(row)
    for key in ['fold', 'seed', 'epoch']:
        out[key] = int(out[key])
    if function:
        for key in ['n', 'n_positive', 'n_zero']:
            out[key] = int(out[key])
        for key in ['mse', 'reference_mse', 'bias_squared', 'variation_gain', 'fit_mean']:
            out[key] = float(out[key])
        require(np.isfinite([out[k] for k in ['mse', 'reference_mse', 'bias_squared', 'variation_gain', 'fit_mean']]).all(),
                'Nonfinite score input')
        require(out['reference_mse'] > 0 and out['mse'] >= 0 and out['bias_squared'] >= 0,
                'Invalid score denominator/error')
        require(out['n'] > 0 and out['n_positive'] + out['n_zero'] == out['n'], 'Invalid scored counts')
        out['skill'] = 1 - out['mse'] / out['reference_mse']
        out['variation_gain_normalized'] = out['variation_gain'] / out['reference_mse']
        out['bias_squared_normalized'] = out['bias_squared'] / out['reference_mse']
    else:
        out['local_gene'] = int(out['local_gene'])
        for key in GEOMETRY:
            out[key] = float(out[key])
            require(np.isfinite(out[key]), 'Nonfinite geometry')
    return out


def unique(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        require(key not in result, f'Duplicate key: {key}')
        result[key] = row
    return result


def validate(scores, geometry):
    gkeys = ['fold', 'seed', 'encoder', 'condition', 'gene']
    g = unique(geometry, gkeys)
    panels = {f: {r['gene'] for r in geometry if r['fold'] == f and r['seed'] == 0
                  and r['encoder'] == 'linear' and r['condition'] == 'high'} for f in range(3)}
    require(all(len(v) == 20 for v in panels.values()), 'Not twenty markers per fold')
    expected = {(f, s, e, c, gene) for f in range(3) for s in SEEDS
                for e in ['linear', 'relu'] for c in ['high', 'low'] for gene in panels[f]}
    require(set(g) == expected, 'Missing/unexpected geometry keys')
    local_ids = {}
    for r in geometry:
        key = (r['fold'], r['gene'])
        require(local_ids.setdefault(key, r['local_gene']) == r['local_gene'], 'Changed marker index')
    for f in range(3):
        require(len({local_ids[f, gene] for gene in panels[f]}) == 20, 'Duplicate marker index')
    donor_fold = {}
    for r in scores:
        require(donor_fold.setdefault(r['donor'], r['fold']) == r['fold'], 'Donor occurs in multiple test folds')
    require(len(donor_fold) == 8 and set(donor_fold.values()) == {0, 1, 2}, 'Wrong test-donor coverage')
    skeys = ['fold', 'seed', 'encoder', 'condition', 'mode', 'donor', 'gene']
    lookup = unique(scores, skeys)
    expected = {(f, s, e, c, mode, donor, gene) for donor, f in donor_fold.items()
                for s in SEEDS for e in ['linear', 'relu'] for c in ['high', 'low']
                for mode in ['full', 'context'] for gene in panels[f]}
    require(set(lookup) == expected, 'Missing/unexpected functional keys')
    references, counts = {}, {}
    for r in scores:
        rk = (r['seed'], r['donor'], r['gene'])
        ref = (r['reference_mse'], r['fit_mean'])
        np.testing.assert_allclose(ref, references.setdefault(rk, ref), rtol=1e-12, atol=1e-12)
        nk = (r['donor'], r['gene'])
        count = (r['n'], r['n_positive'], r['n_zero'])
        require(counts.setdefault(nk, count) == count, 'Different scored cells/counts')
    return panels, donor_fold


def grouped(rows, keys, metrics):
    buckets = defaultdict(list)
    for row in rows:
        buckets[tuple(row[k] for k in keys)].append(row)
    return {key: {metric: float(np.mean([r[metric] for r in group])) for metric in metrics}
            for key, group in buckets.items()}


def archive_metrics(rows, base, metrics, unit):
    # Reproduce original named-gene and PANEL/OTHER_MARKERS summaries exactly.
    result = grouped(rows, base + ['gene'], metrics)
    for name in ['PANEL', 'OTHER_MARKERS']:
        subset = [r for r in rows if name == 'PANEL' or r['gene'] not in ['CLEC10A', 'CD1C']]
        within = grouped(subset, base + [unit], metrics)
        buckets = defaultdict(list)
        for key, value in within.items():
            buckets[key[:-1]].append(value)
        for key, values in buckets.items():
            result[key + (name,)] = {m: float(np.mean([v[m] for v in values])) for m in metrics}
    return result


def verify_archive(path, computed, keys, metrics, function):
    matched = set(); maximum = 0.
    for row in read_csv(path):
        if not chosen(row, function):
            continue
        typed = dict(row); typed['seed'] = int(row['seed'])
        key = tuple(typed[k] for k in keys)
        require(key in computed and key not in matched, 'Unexpected/duplicate archived summary key')
        matched.add(key)
        for metric in metrics:
            actual, expected = computed[key][metric], float(row[metric])
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
            maximum = max(maximum, abs(actual - expected))
    require(matched == set(computed), 'Missing archived summary keys')
    return dict(summary_rows=len(matched), max_absolute_error=maximum)


def interaction(levels):
    values = dict(levels)
    values['linear_low_minus_high'] = levels['linear_low'] - levels['linear_high']
    values['relu_low_minus_high'] = levels['relu_low'] - levels['relu_high']
    values['interaction'] = values['relu_low_minus_high'] - values['linear_low_minus_high']
    return values


def interval(values):
    require(len(values) == 5 and np.isfinite(values).all(), 'Interval requires five finite seed blocks')
    mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
    half = float(t.ppf(.975, 4) * sd / np.sqrt(5))
    return dict(n=5, mean=mean, sd=sd, lower=mean-half, upper=mean+half, values=list(values))


def write_csv(path, rows):
    require(bool(rows), 'Empty output')
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def save(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)


def main(root):
    folder = root / 'mechanism_v5/readouts'
    work = root / 'h1_followup_2026-11-16'
    output = work / 'decoder_interaction'
    require(not output.exists(), 'Preserve existing decoder_interaction output')
    paths = [folder / 'scores.csv', folder / 'marker_geometry.csv', folder / 'SUMMARY.json',
             folder / 'summary/SUMMARY.json', folder / 'summary/seed_metrics.csv',
             folder / 'summary/geometry_seed_metrics.csv', work / 'DECODER_INTERACTION_SPEC.md', Path(__file__)]
    hashes = {str(p.relative_to(root)): sha(p) for p in paths}
    completed = read_json(folder / 'SUMMARY.json')
    summary = read_json(folder / 'summary/SUMMARY.json')
    require(completed['status'] == summary['status'] == 'complete', 'Incomplete original sources')
    for p, digest in summary['input_hashes'].items():
        require(sha(root / p) == digest, 'Original summary input hash mismatch')
    output.mkdir()
    save(output / 'START.json', dict(input_hashes=hashes, script_sha256=sha(Path(__file__)),
         scope='Epoch400 archived prediction interaction only; no new fits', fixtures=fixtures()))
    scores, geometry = [], []
    count = 0
    for row in read_csv(folder / 'scores.csv'):
        count += 1
        if chosen(row, True):
            scores.append(convert(row, True))
    require(count == completed['score_rows'], 'Score receipt row count mismatch')
    count = 0
    for row in read_csv(folder / 'marker_geometry.csv'):
        count += 1
        if chosen(row):
            geometry.append(convert(row))
    require(count == completed['geometry_rows'], 'Geometry receipt row count mismatch')
    panels, donor_fold = validate(scores, geometry)
    fbase = ['seed', 'encoder', 'condition', 'mode']
    gbase = ['seed', 'encoder', 'condition']
    functional = archive_metrics(scores, fbase, FUNCTION, 'donor')
    geometrical = archive_metrics(geometry, gbase, GEOMETRY, 'fold')
    checks = dict(function_archive=verify_archive(folder / 'summary/seed_metrics.csv', functional,
                        fbase + ['gene'], FUNCTION, True),
                  geometry_archive=verify_archive(folder / 'summary/geometry_seed_metrics.csv', geometrical,
                        gbase + ['gene'], GEOMETRY, False),
                  function_rows=len(scores), geometry_rows=len(geometry),
                  panels={str(f):sorted(genes) for f,genes in panels.items()}, donor_folds=donor_fold,
                  remote_identity_replay='Required separately; CSV equality does not verify row identities')
    seed_metrics = []
    for mode, metric, seed in itertools.product(['full', 'context'], FUNCTION, SEEDS):
        levels = {e+'_'+c: functional[seed,e,c,mode,'PANEL'][metric]
                  for e in ['linear','relu'] for c in ['high','low']}
        seed_metrics.append(dict(kind='function',mode=mode,metric=metric,seed=seed,**interaction(levels)))
    for metric, seed in itertools.product(GEOMETRY, SEEDS):
        levels = {e+'_'+c: geometrical[seed,e,c,'PANEL'][metric]
                  for e in ['linear','relu'] for c in ['high','low']}
        seed_metrics.append(dict(kind='geometry',mode='na',metric=metric,seed=seed,**interaction(levels)))
    donor_means = grouped(scores, ['seed','encoder','condition','mode','donor'], FUNCTION)
    donor_interactions = []
    for donor, mode, metric, seed in itertools.product(sorted(donor_fold), ['full','context'], FUNCTION, SEEDS):
        levels = {e+'_'+c: donor_means[seed,e,c,mode,donor][metric]
                  for e in ['linear','relu'] for c in ['high','low']}
        donor_interactions.append(dict(donor=donor,fold=donor_fold[donor],mode=mode,metric=metric,
                                       seed=seed,**interaction(levels)))
    summaries = []
    for kind,mode,metric in sorted({(r['kind'],r['mode'],r['metric']) for r in seed_metrics}):
        records = sorted([r for r in seed_metrics if (r['kind'],r['mode'],r['metric']) == (kind,mode,metric)],
                         key=lambda r:r['seed'])
        require([r['seed'] for r in records] == SEEDS, 'Wrong interval seed identities')
        for quantity in QUANTITIES:
            summaries.append(dict(kind=kind,mode=mode,metric=metric,quantity=quantity,
                                  **interval([r[quantity] for r in records])))
    write_csv(output / 'function_rows.csv', scores)
    write_csv(output / 'geometry_rows.csv', geometry)
    require(all(sha(root/p)==digest for p,digest in hashes.items()), 'Inputs changed during analysis')
    result = dict(status='complete',scope='Exploratory epoch400 interaction; not selected-checkpoint H1 or capacity',
                  seed_metrics=seed_metrics,summaries=summaries,donor_interactions=donor_interactions,
                  checks=checks,input_hashes=hashes)
    save(output / 'RESULTS.json', result)
    save(output / 'DONE.json',dict(status='complete',results_sha256=sha(output/'RESULTS.json'),
         output_hashes={p.name:sha(p) for p in output.iterdir() if p.is_file()}))
    print(json.dumps(dict(status='complete',selected_function_rows=len(scores),selected_geometry_rows=len(geometry),
                         summaries=len(summaries),remote_replay_pending=True)))


def fixtures():
    require(interaction(dict(linear_high=1.,linear_low=3.,relu_high=4.,relu_low=6.))['interaction']==0,
            'Equal-response interaction')
    require(interaction(dict(linear_high=1.,linear_low=3.,relu_high=4.,relu_low=9.))['interaction']==3,
            'Known interaction')
    toy = [dict(donor='a',mse=0.,n=100),dict(donor='b',mse=10.,n=1)]
    donor = grouped(toy,['donor'],['mse'])
    require(np.mean([v['mse'] for v in donor.values()]) == 5., 'Donor-equal mean')
    require(np.average([r['mse'] for r in toy],weights=[r['n'] for r in toy]) != 5., 'Cell weighting distinction')
    try:
        unique([dict(x=1),dict(x=1)],['x'])
    except RuntimeError:
        pass
    else:
        raise RuntimeError('Duplicate fixture failed')
    geom=[];scores=[]
    donors={0:['a','b'],1:['c','d','e'],2:['f','g','h']}
    for f,s,e,c,j in itertools.product(range(3),SEEDS,['linear','relu'],['high','low'],range(20)):
        geom.append(dict(fold=f,seed=s,encoder=e,condition=c,gene=str(j),local_gene=j))
        for mode,donor in itertools.product(['full','context'],donors[f]):
            scores.append(dict(fold=f,seed=s,encoder=e,condition=c,gene=str(j),mode=mode,donor=donor,
                               n=10,n_positive=5,n_zero=5,reference_mse=2.,fit_mean=1.))
    validate(scores,geom)
    for bad in [scores[:-1],scores+[dict(scores[0])], [dict(r,reference_mse=3.) if i==0 else r for i,r in enumerate(scores)]]:
        try:
            validate(bad,geom)
        except (RuntimeError,AssertionError):
            pass
        else:
            raise RuntimeError('Incomplete/duplicate/reference fixture failed')
    result=interval([1.,2.,3.,4.,5.])
    require(result['mean']==3. and result['lower']<3.<result['upper'], 'Paired interval fixture')
    return dict(status='PASS',checks=['paired interaction','donor equal weighting','duplicate keys',
                'missing row','mismatched reference','complete panels','five-seed t interval'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--test',action='store_true')
    args=parser.parse_args()
    if args.test:
        print(json.dumps(fixtures()))
    else:
        main(args.root.resolve())
