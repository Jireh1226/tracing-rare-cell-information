"""Report paired components from saved estimates; no refitting or selection."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


def interval(values):
    assert len(values) == 5 and all(math.isfinite(v) for v in values)
    mean = statistics.mean(values)
    half = 2.7764451051977987 * statistics.stdev(values) / math.sqrt(5)
    return dict(mean=mean, low=mean-half, high=mean+half, seeds=values)


def run(folder):
    destination = folder / 'COMPONENT_CONTRASTS.json'
    if destination.exists():
        raise RuntimeError('Preserve completed component contrasts')
    source = folder / 'seed_components.csv'
    with source.open() as stream:
        records = list(csv.DictReader(stream))
    keys = ['epoch', 'model', 'decoder', 'gene']
    groups = {}
    for row in records:
        groups.setdefault(tuple(row[k] for k in keys), {})[
            row['condition'], int(row['seed'])] = row
    metrics = ['variation_gain_normalized', 'amplitude_normalized',
               'zero_penalty_normalized', 'separation_normalized']
    contrasts = []
    for key, rows in groups.items():
        for first, second in [('low', 'zero'), ('weighted', 'low'), ('low', 'high')]:
            paired = {metric: [float(rows[first, s][metric]) -
                               float(rows[second, s][metric]) for s in range(5)]
                      for metric in metrics}
            paired['separation_minus_amplitude'] = [s-a for s, a in zip(
                paired['separation_normalized'], paired['amplitude_normalized'])]
            for metric, values in paired.items():
                contrasts.append(dict(zip(keys, key)) | dict(
                    contrast=first+' minus '+second, metric=metric) | interval(values))
    support = {}
    donor_file = folder / 'donor_components.csv'
    with donor_file.open() as stream:
        for row in csv.DictReader(stream):
            key = row['donor'], row['gene']
            value = dict(n_positive=int(row['n_positive']), n_zero=int(row['n_zero']))
            assert key not in support or support[key] == value
            support[key] = value
    result = dict(contrasts=contrasts,
                  support=[dict(donor=d, gene=g, **v) for (d, g), v in sorted(support.items())],
                  scope='Exploratory paired five-seed intervals, conditional on observed donors; '
                        'separation-minus-amplitude ordering was added after component inspection.',
                  input_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in [source, donor_file]},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    destination.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(contrasts=len(contrasts), distinct_donor_gene_support=len(support))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    run(parser.parse_args().folder)
