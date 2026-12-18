"""Read-only provenance checks and fixed saved-coefficient prediction replay."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from scipy import sparse

REMOTE = Path('/work/rare-cell-study')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def metrics(y, prediction, reference):
    y, prediction = np.asarray(y), np.asarray(prediction)
    ym, pm = y.mean(), prediction.mean()
    variation = 2 * np.mean((y-ym)*(prediction-pm)) - np.var(prediction)
    result = dict(mse=float(np.mean((y-prediction)**2)),
                  reference_mse=float(np.mean((y-reference)**2)),
                  bias_squared=float((pm-ym)**2), variation_gain=float(variation))
    np.testing.assert_allclose(result['mse'], np.var(y)-variation+result['bias_squared'],
                               atol=1e-12, rtol=1e-12)
    return result


def weights(donors):
    names, counts = np.unique(donors, return_counts=True)
    sizes = dict(zip(names, counts))
    return np.array([1/(len(names)*sizes[d]) for d in donors])


def fixtures():
    y = np.array([0., 1., 2., 3.])
    r = metrics(y, y, 1.5)
    assert r['mse'] == 0 and r['bias_squared'] == 0
    np.testing.assert_allclose(r['variation_gain'], np.var(y))
    r = metrics(y, y+2, 1.5)
    assert r['mse'] == 4 and r['bias_squared'] == 4
    w = weights(np.array(['a', 'b', 'b', 'b']))
    np.testing.assert_allclose(w, [.5, 1/6, 1/6, 1/6])
    z = np.array([[1., 0.], [0., 2.]])
    q, value = np.array([.2, .5]), np.array([3., 7.])
    np.testing.assert_allclose((z-value[:, None]*q)+value[:, None]*q, z)
    return {'status': 'PASS', 'checks': 4}


def run(root):
    root = root.resolve()
    assert root == REMOTE and root.stat().st_uid == os.getuid()
    out = root/'h1_followup_2026-11-16'
    result_path = out/'DECODER_REPLAY.json'
    start_path = out/'DECODER_REPLAY_START.json'
    assert not result_path.exists() and not start_path.exists(), 'Preserve prior attempt'
    folder = root/'mechanism_v5/readouts'
    receipt = json.loads((folder/'SUMMARY.json').read_text())
    assert receipt['status'] == 'complete'
    fit_receipt = json.loads((root/'results/main_fits_v1/SUMMARY.json').read_text())
    fits = [f for f in fit_receipt['fits'] if f['width'] == 8
            and f['condition'] in ('high', 'low') and f['model'] in ('linear', 'relu')]
    assert len(fits) == 60
    expected = {(f, s, a, c) for f in range(3) for s in range(5)
                for a in ('linear', 'relu') for c in ('high', 'low')}
    assert {(f['fold'], f['seed'], f['model'], f['condition']) for f in fits} == expected
    paths = [Path(__file__), out/'DECODER_INTERACTION_SPEC.md', folder/'SUMMARY.json', folder/'summary/SUMMARY.json',
             folder/'scores.csv', folder/'marker_geometry.csv',
             root/'results/main_fits_v1/SUMMARY.json', root/'data/raw/hca_observations.csv.gz']
    for f in range(3):
        data = root/f'data/processed/fold_{f}'
        paths += [data/n for n in ('manifest.json', 'partitions.npz', 'genes.csv', 'expression_log1p.npz')]
        paths += [data/f'samples_seed_{s}.npz' for s in range(5)]
    for fit in fits:
        name = f"f{fit['fold']}_s{fit['seed']}_{fit['model']}_{fit['condition']}_e400"
        paths += [root/fit['run']/'checkpoint_0400.npz',
                  folder/'parts'/f'{name}_coefficients.npz', folder/'parts'/f'{name}_audit.json']
    hashes = {str(p.relative_to(root)): digest(p) for p in paths}
    expected_original = {key for key in hashes if key.startswith(('data/', 'results/main_fits_v1/'))}
    assert expected_original <= set(receipt['input_hashes'])
    for key, original in receipt['input_hashes'].items():
        if key in hashes:
            assert hashes[key] == original, f'Original input changed: {key}'
    # Original summary receipt anchors the tables used by this replay.
    table_receipt = json.loads((folder/'summary/SUMMARY.json').read_text())
    assert table_receipt['status'] == 'complete'
    expected_tables = {'mechanism_v5/readouts/'+name for name in ('scores.csv', 'marker_geometry.csv', 'SUMMARY.json')}
    assert expected_tables == set(table_receipt['input_hashes'])
    for key, original in table_receipt['input_hashes'].items():
        if key in hashes:
            assert hashes[key] == original, f'Original table changed: {key}'
    with start_path.open('x') as stream:
        json.dump(dict(status='started', source_hashes=hashes, fixtures=fixtures()), stream, indent=2)
    started = time.monotonic()
    with gzip.open(root/'data/raw/hca_observations.csv.gz', 'rt', newline='') as stream:
        observations = list(csv.DictReader(stream))
    labels = np.array([r['AuthorCellType'] for r in observations])
    donors = np.array([r['donor_id'] for r in observations])
    scores = {}
    with (folder/'scores.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['readout_set'] == 'reserved' and row['epoch'] == '400' and row['condition'] in ('low', 'high') and row['encoder'] in ('linear', 'relu'):
                key = (int(row['fold']), int(row['seed']), row['encoder'], row['condition'], row['mode'], row['donor'], row['gene'])
                assert key not in scores
                scores[key] = row
    checked_rows = checked_models = identity_models = 0
    largest = {key: 0. for key in ('mse', 'reference_mse', 'bias_squared', 'variation_gain')}
    panel_metadata = []
    for f in range(3):
        data = root/f'data/processed/fold_{f}'
        part = np.load(data/'partitions.npz')
        meta = json.loads((data/'manifest.json').read_text())
        markers = np.array(meta['panel_local']['cDC2'], dtype=int)
        assert len(markers) == 20 and len(set(markers)) == 20
        with (data/'genes.csv').open(newline='') as stream:
            genes = list(csv.DictReader(stream))
        names = [genes[k]['gene_symbols'] for k in markers]
        reserved = part['probe'][labels[part['probe']] == 'cDC2']
        test = part['test'][labels[part['test']] == 'cDC2']
        assert len(reserved) == 100 and len(set(reserved)) == 100
        assert not np.isin(reserved, np.r_[part['train'], part['validation'], part['test']]).any()
        assert not set(donors[reserved]) & set(donors[test])
        assert set(donors[test]) == set(meta['test_donors'])
        panel_metadata.append(dict(fold=f, genes=names, test_donors=meta['test_donors'], reserved_rows=reserved.tolist()))
        x = sparse.load_npz(data/'expression_log1p.npz').astype(np.float64)
        train_y = x[reserved][:, markers].toarray()
        test_y = x[test][:, markers].toarray()
        wr = weights(donors[reserved])
        for fit in [v for v in fits if v['fold'] == f]:
            s, model, condition = fit['seed'], fit['model'], fit['condition']
            name = f'f{f}_s{s}_{model}_{condition}_e400'
            saved = np.load(folder/'parts'/f'{name}_coefficients.npz')
            audit = json.loads((folder/'parts'/f'{name}_audit.json').read_text())
            samples = np.load(data/f'samples_seed_{s}.npz')
            seen = samples['low'][labels[samples['low']] == 'cDC2']
            assert len(seen) == 100
            np.testing.assert_array_equal(saved['reserved_rows'], reserved)
            np.testing.assert_array_equal(saved['seen_rows'], seen)
            np.testing.assert_array_equal(audit['reserved_rows'], reserved)
            assert not np.isin(reserved, samples[condition]).any()
            assert audit['identity'] == dict(fold=f, seed=s, encoder=model, condition=condition, epoch=400)
            reference = weights(donors[seen]) @ x[seen][:, markers].toarray()
            np.testing.assert_allclose(reference, audit['reference_mean'], atol=1e-12, rtol=1e-12)
            Q = saved['basis']
            assert Q.shape == (8, 2000)
            np.testing.assert_allclose(Q@Q.T, np.eye(8), atol=2e-12, rtol=2e-12)
            W = np.load(root/fit['run']/'checkpoint_0400.npz')['W'].astype(float)
            np.testing.assert_allclose((W@Q.T)@Q, W, atol=1e-10, rtol=1e-10)
            identity_models += 1
            for j, gene in enumerate(names):
                for mode in ('full', 'context'):
                    for donor in meta['test_donors']:
                        row = scores[(f, s, model, condition, mode, donor, gene)]
                        mask = donors[test] == donor
                        assert int(row['n']) == int(mask.sum())
                        assert int(row['n_positive']) == int((test_y[mask, j] > 0).sum())
                        assert int(row['n_zero']) == int((test_y[mask, j] == 0).sum())
                        np.testing.assert_allclose(float(row['fit_mean']), wr@train_y[:, j], atol=2e-10, rtol=2e-10)
                        np.testing.assert_allclose(float(row['reference_mse']), np.mean((test_y[mask, j]-reference[j])**2), atol=2e-10, rtol=2e-10)
            if s != 0:
                continue
            z = np.asarray(x[test]@Q.T)
            for j, k in enumerate(markers):
                for mode in ('full', 'context'):
                    zz = z if mode == 'full' else z-test_y[:, j, None]*Q[:, k]
                    key = f'reserved_{mode}_{j}'
                    pred = (zz@saved[key+'_coef']+saved[key+'_intercept']).ravel()
                    for donor in meta['test_donors']:
                        mask = donors[test] == donor
                        row = scores[(f, s, model, condition, mode, donor, names[j])]
                        calc = metrics(test_y[mask, j], pred[mask], reference[j])
                        for metric, value in calc.items():
                            err = abs(value-float(row[metric]))
                            largest[metric] = max(largest[metric], err)
                            np.testing.assert_allclose(value, float(row[metric]), atol=2e-10, rtol=2e-10)
                        checked_rows += 1
            checked_models += 1
    assert identity_models == 60 and checked_models == 12 and checked_rows == 1280
    assert len(scores) == 6400
    assert all(digest(root/key) == value for key, value in hashes.items())
    result = dict(status='PASS', scope='saved readout provenance and fixed coefficient replay; no training',
                  identity_models=identity_models, replay_models=checked_models, replay_score_rows=checked_rows,
                  identity_score_rows=len(scores), maximum_absolute_discrepancies=largest,
                  panel_metadata=panel_metadata, source_hashes=hashes, seconds=time.monotonic()-started,
                  fixtures=fixtures())
    with result_path.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps({k: result[k] for k in ('status', 'identity_models', 'replay_models', 'replay_score_rows',
                                           'maximum_absolute_discrepancies', 'seconds')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--root', type=Path, default=REMOTE)
    args = parser.parse_args()
    if args.test:
        print(json.dumps(fixtures()))
    else:
        run(args.root)
