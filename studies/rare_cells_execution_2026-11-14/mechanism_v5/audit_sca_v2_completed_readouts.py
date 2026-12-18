"""Completion-gated, independent readout artifact and prediction audit. No training."""
import argparse
import hashlib
import itertools
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t
from threadpoolctl import threadpool_limits


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def ap_prepared(scores):
    scores = np.asarray(scores)
    assert np.isfinite(scores).all()
    order = np.argsort(-scores, kind='stable')
    ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(order)-1]
    def ap(labels):
        ranked = np.asarray(labels, dtype=int)[order]
        tp = np.cumsum(ranked)[ends]
        assert 0 < tp[-1] < len(ranked)
        return float(np.sum(np.diff(np.r_[0, tp]) * (tp/(ends+1))) / tp[-1])
    return ap


def measured(labels, scores, donor):
    ap = ap_prepared(scores)
    actual = ap(labels)
    seed = 100000 + int(donor.split('BM')[-1])
    rng = np.random.default_rng(seed)
    null = np.asarray([ap(rng.permutation(labels)) for _ in range(100)])
    return dict(AP=actual, prevalence=float(np.mean(labels)), n=len(labels),
                positives=int(np.sum(labels)), shuffle_mean_AP=float(null.mean()),
                AP_minus_shuffle=actual-float(null.mean()), shuffle_sd=float(null.std(ddof=1)),
                permutation_seed=seed)


def ci(values):
    a = np.asarray(values, dtype=float)
    assert a.shape == (5,) and np.isfinite(a).all()
    mean = math.fsum(a)/5
    sd = math.sqrt(math.fsum((a-mean)**2)/4)
    radius = t.ppf(.975, 4)*sd/math.sqrt(5)
    return dict(mean=mean, low=mean-radius, high=mean+radius, seeds=a.tolist())


def compare_ci(recomputed, saved):
    for key in ('mean', 'low', 'high'):
        assert abs(recomputed[key]-saved[key]) <= 1e-12, (key, recomputed, saved)
    np.testing.assert_allclose(recomputed['seeds'], saved['seeds'], rtol=0, atol=1e-12)


def audit(root):
    assert root.resolve() == Path('/work/rare-cell-study')
    wall, cpu = time.monotonic(), time.process_time()
    here = root/'mechanism_v5'
    done_path = here/'SCA_READOUT_DONE.json'
    if not done_path.exists():
        print(json.dumps(dict(status='not_ready', message='No predictions or model selections opened.')))
        return
    assert read(done_path)['status'] == 'complete'
    # Analytic AP fixtures include ties; this audit does not import the producer metric.
    assert abs(ap_prepared([.9, .9, .1])([1, 0, 1])-7/12) < 1e-14
    assert abs(ap_prepared([0., 0., 0.])([1, 0, 1])-2/3) < 1e-14
    assert ap_prepared([3., 2., 1.])([1, 1, 0]) == 1.
    folder = here/'sca_v2_readouts'
    source = folder/'SUMMARY.json'
    completed = read(source)
    start = read(folder/'START.json')
    timing = read(folder/'TIMING_GATE.json')
    results_path = here/'sca_v2_analysis/SUMMARY.json'
    results = read(results_path)
    original_path = root/'results/analysis_v1/RESULTS.json'
    original = read(original_path)
    main_path = root/'results/main_fits_v1/SUMMARY.json'
    main = read(main_path)
    old_readouts_path = root/'results/readouts_v1/SUMMARY.json'
    old_readouts = read(old_readouts_path)
    representations = read(here/'sca_v2_fits/SUMMARY.json')
    assert all(x['status'] == 'complete' for x in
               (completed, results, original, main, old_readouts, representations))
    assert timing['passed'] and not timing['test_outcomes_scored'] and not completed['test_outcomes_scored']
    assert completed['input_hashes'] == start['input_hashes']
    hashes = dict(completed['input_hashes'])
    for p in (done_path, source, results_path, original_path, main_path, old_readouts_path,
              here/'sca_v2_analysis/donor_scores.csv', here/'sca_v2_analysis/seed_metrics.csv', Path(__file__)):
        hashes[str(p.relative_to(root))] = sha(p)
    for name, value in hashes.items():
        assert sha(root/name) == value, name
    assert original['main_fits_sha256'] == old_readouts['main_fits_sha256'] == sha(main_path)
    assert original['readouts_sha256'] == sha(old_readouts_path)
    assert old_readouts['readout_code_sha256'] == sha(root/'scripts/readouts.py')
    assert results['selection_sha256'] == sha(source)
    assert results['original_analysis_sha256'] == sha(original_path)
    assert results['main_fits_sha256'] == sha(main_path)
    keys = lambda r: (r['fold'], r['seed'], r['condition'], r['role'])
    expected = set(itertools.product(range(3), range(5), ('high', 'low'), ('primary', 'sensitivity')))
    records = completed['records']
    assert len(records) == 60 and {keys(r) for r in records} == expected
    represented = {keys(r): r for r in representations['records']}
    mains = {(r['fold'], r['seed'], r['condition'], r['width_role']): r for r in main['fits']
             if r['model'] == 'relu' and r['condition'] in ('high', 'low')}
    old_lookup = {r['source_run']: r for r in old_readouts['records']}
    original_lookup = {r['run']: r for r in original['records']}
    assert set(mains) == expected
    obs = pd.read_csv(root/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    labels = (obs.AuthorCellType == 'cDC2').to_numpy()
    related = obs.AuthorCellType.isin(['cDC2', 'Pre-cDC']).to_numpy()
    donors = obs.donor_id.to_numpy()
    matrices, partitions, manifests = {}, {}, {}
    for f in range(3):
        base = root/f'data/processed/fold_{f}'
        matrices[f] = sparse.load_npz(base/'expression_log1p.npz')
        partitions[f] = dict(np.load(base/'partitions.npz', allow_pickle=False))
        manifests[f] = read(base/'manifest.json')
        probe = partitions[f]['probe']
        assert len(probe) == np.unique(probe).size == 500
        assert int(labels[probe].sum()) == 100
        assert int(np.sum(obs.AuthorCellType.to_numpy()[probe] == 'Pre-cDC')) == 100
        assert not np.intersect1d(probe, partitions[f]['validation']).size
        assert not np.intersect1d(probe, partitions[f]['test']).size
        assert set(donors[probe]) <= set(manifests[f]['train_donors'])
    donor_rows = []
    artifact_hashes = {}
    max_scaler_error = 0.
    linear_iterations = []
    for record in records:
        key = keys(record)
        f, seed, condition, role = key
        rep, orig_fit = represented[key], mains[key]
        assert record['width'] == rep['width'] == orig_fit['width']
        base = root/record['folder']
        assert base == folder/f'f{f}_s{seed}_{condition}_{role}'
        artifacts = dict(record['artifact_hashes'])
        assert set(artifacts) == {'scaler.npz', 'linear.npz', 'mlp.npz'}
        artifacts.update({'scores.npz': record['scores_sha256'], 'selection.json': record['selection_sha256']})
        for name, value in artifacts.items():
            assert sha(base/name) == value
            artifact_hashes[str((base/name).relative_to(root))] = value
        choice = read(base/'selection.json')
        assert choice['seed'] == seed and choice['tuning_budget_per_family'] == 9
        assert choice['selection_scope'] == 'training/validation only'
        configs = choice['configurations']
        linear = [c for c in configs if c['family'] == 'linear']
        mlp = [c for c in configs if c['family'] == 'MLP']
        assert len(configs) == 18 and len(linear) == len(mlp) == 9
        np.testing.assert_array_equal([c['C'] for c in linear], np.logspace(-4, 4, 9))
        assert [(c['learning_rate'], c['weight_decay']) for c in mlp] == list(itertools.product([1e-4, 1e-3, 1e-2], [0., 1e-4, 1e-2]))
        for c in configs:
            assert math.isfinite(c['validation_related_ap']) and 0 <= c['validation_related_ap'] <= 1
            assert not c.get('warnings')
        for c in linear:
            assert all(0 < n < 5000 for n in c['iterations'])
            linear_iterations.extend(c['iterations'])
        for c in mlp:
            curve = np.asarray(c['validation_bce_curve'])
            assert curve.shape == (101,) and np.isfinite(curve).all()
            assert c['selected_epoch'] == int(np.argmin(curve))
            assert c['validation_bce'] == float(curve[c['selected_epoch']])
        assert choice['linear'] == max(linear, key=lambda c: c['validation_related_ap'])
        winner = max(mlp, key=lambda c: c['validation_related_ap'])
        assert choice['MLP'] == {k: v for k, v in winner.items() if k != 'validation_bce_curve'}
        with np.load(base/'linear.npz', allow_pickle=False) as model:
            assert model['coefficient'].shape == (1, record['width']) and model['intercept'].shape == (1,)
            assert all(np.isfinite(model[k]).all() for k in model.files)
        with np.load(base/'mlp.npz', allow_pickle=False) as model:
            expected_shapes = {'0.weight': (256, record['width']), '0.bias': (256,),
                               '2.weight': (1, 256), '2.bias': (1,)}
            assert set(model.files) == set(expected_shapes)
            assert all(model[k].shape == shape and np.isfinite(model[k]).all() for k, shape in expected_shapes.items())
        loading_path = root/rep['loadings_path']
        assert sha(loading_path) == rep['loadings_sha256']
        with np.load(loading_path, allow_pickle=False) as load:
            features = np.asarray(matrices[f][partitions[f]['probe']]@load['loadings'], dtype=np.float32)
        mean = features.mean(0, dtype=np.float64)
        std = features.std(0, dtype=np.float64)
        std[std < 1e-6] = 1
        with np.load(base/'scaler.npz', allow_pickle=False) as scaler:
            for name, expected_value in (('mean', mean), ('std', std)):
                assert scaler[name].shape == (record['width'],) and np.isfinite(scaler[name]).all()
                error = float(np.max(np.abs(scaler[name]-expected_value)))
                max_scaler_error = max(max_scaler_error, error)
                np.testing.assert_allclose(scaler[name], expected_value, atol=1e-9, rtol=1e-9)
        old_info = old_lookup[orig_fit['run']]
        old_base = root/old_info['readout_folder']
        assert sha(old_base/'scores.npz') == old_info['scores_sha256']
        assert sha(old_base/'selection.json') == old_info['selection_sha256']
        artifact_hashes[str((old_base/'scores.npz').relative_to(root))] = old_info['scores_sha256']
        previous = original_lookup[orig_fit['run']]
        assert set(previous['donors']) == set(manifests[f]['test_donors'])
        test = partitions[f]['test']
        with np.load(base/'scores.npz', allow_pickle=False) as sca_scores, np.load(old_base/'scores.npz', allow_pickle=False) as old_scores:
            for arm, values, name in [('SCA_MLP', sca_scores, 'mlp'), ('SCA_linear', sca_scores, 'linear'),
                                       ('original_MLP', old_scores, 'mlp'), ('original_linear', old_scores, 'linear')]:
                score = values[name]
                assert score.shape == (len(obs),) and np.isfinite(score).all()
                for donor in manifests[f]['test_donors']:
                    rows = test[(donors[test] == donor)&related[test]]
                    q = measured(labels[rows], score[rows], donor)
                    if arm.startswith('original'):
                        saved = previous['donors'][donor]['identification'][name]
                        for metric, value in q.items():
                            assert abs(saved[metric]-value) < 1e-12, (key, donor, arm, metric)
                    donor_rows.append(dict(fold=f, seed=seed, condition=condition, role=role,
                                           width=record['width'], donor=donor, arm=arm, **q))
    frame = pd.DataFrame(donor_rows)
    identity = ['fold', 'seed', 'condition', 'role', 'donor', 'arm']
    assert len(frame) == 640 and not frame.duplicated(identity).any()
    saved_frame = pd.read_csv(here/'sca_v2_analysis/donor_scores.csv')
    assert len(saved_frame) == 640 and not saved_frame.duplicated(identity).any()
    merged = frame.merge(saved_frame, on=identity, suffixes=('_audit', '_saved'), validate='one_to_one')
    metrics = ['AP', 'prevalence', 'n', 'positives', 'shuffle_mean_AP', 'AP_minus_shuffle', 'shuffle_sd', 'permutation_seed']
    maximum_metric_error = 0.
    for metric in metrics:
        difference = np.abs(merged[metric+'_audit']-merged[metric+'_saved'])
        maximum_metric_error = max(maximum_metric_error, float(difference.max()))
        assert difference.max() < 1e-12, metric
    grouping = ['role', 'condition', 'seed', 'arm']
    counts = frame.groupby(grouping).donor.agg(['size', 'nunique'])
    assert (counts['size'] == 8).all() and (counts['nunique'] == 8).all()
    grouped = frame.groupby(grouping, as_index=False)[['AP', 'AP_minus_shuffle']].mean()
    saved_seed = pd.read_csv(here/'sca_v2_analysis/seed_metrics.csv')
    checked_seed = grouped.merge(saved_seed, on=grouping, suffixes=('_audit', '_saved'), validate='one_to_one')
    assert len(checked_seed) == 80
    for metric in ('AP', 'AP_minus_shuffle'):
        np.testing.assert_allclose(checked_seed[metric+'_audit'], checked_seed[metric+'_saved'], rtol=0, atol=1e-12)
    recomputed = {}
    for role, condition in itertools.product(('primary', 'sensitivity'), ('low', 'high')):
        subset = grouped[(grouped.role == role)&(grouped.condition == condition)]
        pivot = subset.pivot(index='seed', columns='arm', values='AP').reindex(range(5))
        levels = {a: ci(pivot[a].to_numpy()) for a in pivot.columns}
        comparisons = {
            'SCA_MLP_minus_original_MLP': ci((pivot.SCA_MLP-pivot.original_MLP).to_numpy()),
            'descriptive_SCA_linear_minus_original_linear': ci((pivot.SCA_linear-pivot.original_linear).to_numpy())}
        saved = results['results'][role+'_'+condition]
        for arm, value in levels.items():
            compare_ci(value, saved['levels'][arm])
        for name, value in comparisons.items():
            compare_ci(value, saved[name])
        recomputed[role+'_'+condition] = dict(levels=levels, **comparisons)
    old_secondary = read(root/'results/secondary_selection_v1/SUMMARY.json')
    prior = old_secondary['wall_seconds']
    assert prior == completed['prior_secondary_seconds']
    projected = prior+1.5*60*max(timing['elapsed_seconds']/2, max(r['seconds'] for r in timing['records']))
    assert abs(projected-timing['estimated_seconds']) < 1e-8 and timing['cap'] == 28800
    assert prior+completed['elapsed_seconds'] <= 28800
    assert completed['elapsed_seconds'] >= sum(r['seconds'] for r in records)
    for name, value in hashes.items():
        assert sha(root/name) == value, name
    for name, value in artifact_hashes.items():
        assert sha(root/name) == value, name
    receipt = dict(status='passed', utc=datetime.now(timezone.utc).isoformat(),
                   families_checked=60, logistic_configs_checked=540, mlp_configs_checked=540,
                   largest_logistic_iteration_count=max(linear_iterations), warnings=0,
                   donor_arm_scores_recomputed=640, permutation_AP_values_recomputed=64000,
                   intervals_recomputed=24, maximum_donor_metric_error=maximum_metric_error,
                   maximum_scaler_error=max_scaler_error, artifact_hashes_checked=len(artifact_hashes),
                   all_original_readout_code_hashes_match=True,
                   previous_secondary_seconds=prior, new_readout_seconds=completed['elapsed_seconds'],
                   total_secondary_seconds=prior+completed['elapsed_seconds'], secondary_cap_seconds=28800,
                   audit_cpu_seconds=time.process_time()-cpu, audit_wall_seconds=time.monotonic()-wall,
                   results=recomputed, input_hashes=hashes,
                   scope='No fitting. Independent tie-aware AP computation from both SCA and original saved predictions; scaler recomputed from reserved rows; saved model arrays/hashes and unchanged original selection rules checked.',
                   limitations='Saved neural logits were not recomputed from neural weights. Historical execution time is audited for ledger consistency, not independently measured retrospectively.')
    destination = here/'SCA_V2_READOUT_AUDIT.json'
    assert not destination.exists(), 'Preserve completed audit'
    destination.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({k: receipt[k] for k in ('status', 'families_checked', 'donor_arm_scores_recomputed',
                                             'intervals_recomputed', 'maximum_donor_metric_error',
                                             'maximum_scaler_error', 'total_secondary_seconds', 'audit_cpu_seconds')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        audit(args.root)
