"""Independently recompute saved secondary AP, donor means and paired intervals.

Reporting audit only. No fitting, selection changes or new comparisons.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import average_precision_score

from build_raw_cache import ROOT, save_json, sha256


def check_interval(values, recorded):
    values = np.asarray(values, dtype=float)
    assert len(values) == 5 and np.isfinite(values).all()
    mean = values.mean()
    half = t.ppf(.975, 4) * values.std(ddof=1) / np.sqrt(5)
    np.testing.assert_allclose(
        [recorded['mean'], recorded['low'], recorded['high']],
        [mean, mean-half, mean+half], rtol=1e-10, atol=1e-12)


def main():
    assert Path.cwd().resolve() == ROOT
    destination = ROOT/'results/secondary_analysis_audit_v1.json'
    assert not destination.exists()
    selection_path = ROOT/'results/secondary_selection_v1/SUMMARY.json'
    analysis_path = ROOT/'results/secondary_analysis_v1/SUMMARY.json'
    selection = json.loads(selection_path.read_text())
    analysis = json.loads(analysis_path.read_text())
    assert selection['status'] == analysis['status'] == 'complete'
    assert analysis['selection_sha256'] == sha256(selection_path)
    assert len(selection['records']) == 60 and not selection['sca_records']
    main_path = ROOT/'results/analysis_v1/RESULTS.json'
    assert analysis['main_analysis_sha256'] == sha256(main_path)
    main = {r['run']: r for r in json.loads(main_path.read_text())['records']}
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz', index_col=0,
                      low_memory=False)
    labels = (obs.AuthorCellType == 'cDC2').to_numpy()
    related = obs.AuthorCellType.isin(['cDC2', 'Pre-cDC']).to_numpy()
    donors = obs.donor_id.to_numpy()
    keys = ['fold', 'seed', 'condition', 'width_role', 'width', 'donor', 'arm']
    measured = []
    for record in selection['records']:
        folder = ROOT/record['folder']
        details = json.loads((folder/'selection.json').read_text())
        parts = np.load(ROOT/f'data/processed/fold_{record["fold"]}/partitions.npz')
        test = parts['test']
        scores = {arm: np.load(folder/r['score_file'])['scores']
                  for arm, r in details['arms'].items()}
        for donor in np.unique(donors[test]):
            rows = test[(donors[test] == donor) & related[test]]
            base = {k: record[k] for k in keys[:5]}
            base['donor'] = donor
            for arm, values in scores.items():
                measured.append(base | {'arm': arm,
                    'AP': float(average_precision_score(labels[rows], values[rows]))})
            for arm, family in [('original_linear', 'linear'), ('original_MLP', 'mlp')]:
                ap = main[record['source_run']]['donors'][donor]['identification'][family]['AP']
                measured.append(base | {'arm': arm, 'AP': ap})
    fresh = pd.DataFrame(measured).set_index(keys).sort_index()
    saved = pd.read_csv(ROOT/'results/secondary_analysis_v1/donor_scores.csv').set_index(keys).sort_index()
    assert len(fresh) == len(saved) == 960
    pd.testing.assert_index_equal(fresh.index, saved.index)
    np.testing.assert_allclose(fresh.AP, saved.AP, rtol=1e-12, atol=1e-12)
    means = fresh.reset_index().groupby(['width_role', 'condition', 'seed', 'arm']).AP.mean()
    saved_means = pd.read_csv(ROOT/'results/secondary_analysis_v1/seed_summaries.csv')
    saved_means = saved_means.set_index(['width_role', 'condition', 'seed', 'arm']).AP.sort_index()
    pd.testing.assert_index_equal(means.index, saved_means.index)
    np.testing.assert_allclose(means, saved_means, rtol=1e-12, atol=1e-12)
    checked = 0
    for role in ['primary', 'sensitivity']:
        for condition in ['high', 'low']:
            group = means.loc[(role, condition)].unstack('arm').sort_index()
            details = analysis['comparisons'][f'{role}_{condition}']
            for arm, ci in details['AP'].items():
                check_interval(group[arm], ci)
                checked += 1
            for contrast, ci in details['paired_differences'].items():
                a, b = contrast.split('_minus_')
                check_interval(group[a]-group[b], ci)
                checked += 1
    assert checked == 44
    save_json(destination, {'status': 'passed', 'donor_arm_rows': 960,
        'seed_arm_means': len(means), 'intervals': checked,
        'max_AP_difference': float(np.max(np.abs(fresh.AP-saved.AP))),
        'selection_sha256': sha256(selection_path), 'analysis_sha256': sha256(analysis_path),
        'script_sha256': sha256(Path(__file__)),
        'scope': 'Secondary AP and aggregation only; no new models or comparisons.'})
    print(json.dumps({'secondary_analysis_audit': 'passed', 'donor_rows': 960,
                      'intervals': checked}))


if __name__ == '__main__':
    main()
