"""Independent fixed-code provenance, split and arithmetic audit, without fitting."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'amendment_v2'))
from common import digest, guard, now, save


def verify(root):
    checks = {}
    original = json.loads((root / 'manifests/gpu1_recovery_source_lock.json').read_text())
    for path, expected in original.items():
        assert digest(root / path) == expected, path
    checks['original_source_hashes'] = len(original)
    models = json.loads((root / 'results/main_fits_v1/SUMMARY.json').read_text())['fits']
    for model in models:
        assert digest(root / model['run'] / 'selected.npz') == model['selected_sha256']
    checks['original_selected_models'] = len(models)
    raw = json.loads((root / 'manifests/raw_cache.json').read_text())
    for key, name in [('counts_sha256', 'hca_counts.npz'),
                      ('obs_sha256', 'hca_observations.csv.gz'),
                      ('genes_sha256', 'gene_metadata.csv.gz')]:
        assert digest(root / 'data/raw' / name) == raw[key]
    checks['original_raw_inputs'] = 3
    manifest = json.loads((HERE / 'PRE_RUN_MANIFEST.json').read_text())
    for path, expected in manifest['sources'].items():
        assert digest(HERE / path) == expected
    checks['prospective_assay_sources'] = len(manifest['sources'])

    obs = pd.read_csv(root / 'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    labels, donors = obs.AuthorCellType.to_numpy(), obs.donor_id.to_numpy()
    tables = []; n_codes = 0
    for fold in range(3):
        folder = HERE / f'fold_{fold}'
        metadata = json.loads((folder / 'SUMMARY.json').read_text())
        for path, expected in metadata['input_hashes'].items():
            assert digest(root / path) == expected
        data = root / f'data/processed/fold_{fold}'
        parts = np.load(data / 'partitions.npz')
        forbidden = set(np.concatenate([parts['probe'], parts['validation'], parts['test']]))
        audit = json.loads((folder / 'audit.json').read_text())
        for record in audit:
            name = f"f{fold}_s{record['seed']}_{record['condition']}_{record['model']}_e{record['epoch']}"
            coefficients = folder / 'coefficients' / (name + '.npz')
            assert digest(root / record['checkpoint']) == record['checkpoint_sha256']
            assert digest(coefficients) == record['coefficient_sha256']
            c = np.load(coefficients)
            sample = np.load(data / f"samples_seed_{record['seed']}.npz")
            expected_rows = sample['low'][labels[sample['low']] == 'cDC2']
            np.testing.assert_array_equal(c['conditional_rows'], expected_rows)
            assert len(c['conditional_rows']) == 100 and not set(c['conditional_rows']) & forbidden
            assert set(c['conditional_rows']) <= set(parts['train'])
            training_donors, counts = np.unique(donors[c['conditional_rows']], return_counts=True)
            count = dict(zip(training_donors, counts))
            expected_weight = np.array([1/(len(count)*count[d]) for d in donors[c['conditional_rows']]])
            np.testing.assert_allclose(c['conditional_weights'], expected_weight, atol=1e-14)
            n_codes += 1
        tables.append(pd.read_csv(folder / 'conditional.csv'))
    assert n_codes == 240
    checks['checkpoint_coefficient_and_training_row_audits'] = n_codes
    raw_scores = pd.concat(tables, ignore_index=True)
    np.testing.assert_allclose(raw_scores.mse,
        raw_scores.bias_squared + raw_scores.prediction_variance + raw_scores.truth_variance
        - 2*raw_scores.covariance, rtol=1e-10, atol=1e-10)
    raw_scores['variation_gain'] = 2*raw_scores.covariance-raw_scores.prediction_variance
    raw_scores['variation_skill'] = raw_scores.variation_gain/raw_scores.mean_mse
    raw_scores['bias_gain'] = raw_scores.mean_mse-raw_scores.truth_variance-raw_scores.bias_squared
    metrics = ['mse', 'mean_mse', 'skill', 'bias_squared', 'prediction_variance',
               'truth_variance', 'covariance', 'variation_gain', 'variation_skill', 'bias_gain']
    keys = ['seed', 'epoch', 'model', 'condition', 'decoder', 'subset']
    panel = raw_scores.groupby(keys+['donor'], as_index=False)[metrics].mean()
    panel['gene'] = 'PANEL'
    all_rows = pd.concat([raw_scores[keys+['donor', 'gene']+metrics], panel], ignore_index=True)
    expected = all_rows.groupby(keys+['gene'])[metrics].mean().sort_index()
    saved = pd.read_csv(HERE / 'summary/conditional_seed_means.csv').set_index(keys+['gene']).sort_index()
    assert expected.index.equals(saved.index)
    np.testing.assert_allclose(expected[metrics], saved[metrics], rtol=1e-10, atol=1e-12)
    checks['equal_donor_seed_rows_recomputed'] = len(expected)
    summary = json.loads((HERE / 'summary/SUMMARY.json').read_text())
    intervals = 0
    for category in ['levels', 'contrasts', 'time_changes', 'oracle_levels']:
        for row in summary[category]:
            v = np.asarray(row['seeds']); assert len(v) == 5
            half = t.ppf(.975, 4)*v.std(ddof=1)/np.sqrt(5)
            np.testing.assert_allclose([row['mean'], row['low'], row['high']],
                [v.mean(), v.mean()-half, v.mean()+half], rtol=1e-10, atol=1e-12)
            intervals += 1
    checks['intervals_recomputed'] = intervals

    components = pd.read_csv(HERE / 'expression_components_fixed/donor_components.csv')
    for suffix in ['', '_normalized']:
        np.testing.assert_allclose(components['variation_gain'+suffix],
            components['amplitude'+suffix]+components['zero_penalty'+suffix]+components['separation'+suffix],
            rtol=1e-10, atol=1e-12)
    assert (components.zero_penalty <= 1e-12).all()
    assert (components.reference_mse > 0).all()
    checks['exact_component_rows'] = len(components)
    component_manifest = json.loads((HERE / 'expression_components_fixed/SUMMARY.json').read_text())
    for path, expected in component_manifest['input_hashes'].items():
        assert digest(root / path) == expected
    checks['component_input_hashes'] = len(component_manifest['input_hashes'])

    # This guards queued analysis without reading or selecting new outcomes.
    watcher = json.loads((HERE / 'temporal/postprocess_job_v2.json').read_text())
    for path, expected in watcher['hashes'].items():
        assert digest(root / path) == expected, path
    checks['queued_analysis_source_input_hashes'] = len(watcher['hashes'])
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args(); root = guard(args.root)
    target = HERE / 'FIXED_INDEPENDENT_AUDIT.json'
    if target.exists():
        raise RuntimeError('Preserve completed audit')
    try:
        with threadpool_limits(limits=1):
            checks = verify(root)
    except Exception as error:
        save(target, dict(status='failed', utc=now(), error=repr(error), script_sha256=digest(__file__)))
        raise
    save(target, dict(status='passed', utc=now(), checks=checks, script_sha256=digest(__file__),
        scope='Fixed-code arithmetic and provenance; temporal outcomes and scientific review remain pending.'))
    print(json.dumps(checks))
