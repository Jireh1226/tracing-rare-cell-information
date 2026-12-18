"""Artificial fixtures test aggregation and joint hypothesis rules, not biology."""
import json

import numpy as np
import pandas as pd

import summarize_results as report


def artificial_records(failed_retention=False):
    records = []
    test_donors = [[3, 7, 8], [1, 6], [2, 4, 5]]
    for model, role in [('relu', 'primary'), ('relu', 'sensitivity'), ('linear', 'primary')]:
        for seed in range(5):
            for fold, donors in enumerate(test_donors):
                for condition in ['high', 'low', 'weighted']:
                    A = .3+.03*fold+.001*seed
                    if condition != 'high':
                        A -= .10-.005*seed
                    if condition == 'weighted':
                        A += .05+.002*seed
                    row = {'model': model, 'width_role': role, 'seed': seed,
                           'fold': fold, 'condition': condition, 'geometry': {'A': A}, 'donors': {}}
                    for donor in donors:
                        retention = -.05 if failed_retention and condition == 'low' else .3+.01*donor
                        ap = .3+.01*donor+.001*seed
                        detail = {'errors': {'target': {'marker_mse': 1-retention,
                                                       'mean_predictor_mse': 1.,
                                                       'retention_score': retention}},
                                  'identification': {'mlp': {'AP': ap, 'AP_minus_shuffle': ap-.2,
                                                              'shuffle_mean_AP': .2},
                                                     'linear': {'AP': ap-.01}}, 'cross_terms': {}}
                        for group in ['target_markers', 'reference_markers', 'remaining_genes']:
                            detail['cross_terms'][group] = {'target': {
                                'removed_minus_intact_mse': .01,
                                'mean_replaced_minus_intact_mse': .005}}
                        row['donors'][f'HCA_BM_BM{donor}'] = detail
                    records.append(row)
    return records


def run_fixture(tmp_path, monkeypatch, failed=False):
    monkeypatch.setattr(report, 'ROOT', tmp_path)
    monkeypatch.chdir(tmp_path)
    folder = tmp_path/'results/analysis_v1'
    folder.mkdir(parents=True)
    (folder/'RESULTS.json').write_text(json.dumps({'status': 'complete',
                                                'records': artificial_records(failed)}))
    report.main()
    return folder, json.loads((folder/'SUMMARY.json').read_text())


def test_donor_equal_aggregation_with_unequal_fold_sizes(tmp_path, monkeypatch):
    folder, result = run_fixture(tmp_path, monkeypatch)
    table = pd.read_csv(folder/'seed_summaries.csv')
    row = table[(table.model == 'relu') & (table.width_role == 'primary') &
                (table.seed == 0) & (table.condition == 'high')].iloc[0]
    np.testing.assert_allclose(row.MLP_AP, .345, atol=1e-14)
    np.testing.assert_allclose(row.A, .33, atol=1e-14)
    np.testing.assert_allclose(result['hypotheses']['primary']['C_A']['seeds'],
                               [-.10, -.095, -.09, -.085, -.08], atol=1e-14)
    assert result['hypotheses']['primary']['H1_statistical_joint_verdict'] == 'supported'
    assert result['hypotheses']['primary']['H2_directional_verdict'] == 'supported'


def test_geometry_cannot_rescue_failed_retention(tmp_path, monkeypatch):
    _, result = run_fixture(tmp_path, monkeypatch, failed=True)
    primary = result['hypotheses']['primary']
    assert primary['C_A']['high'] < 0
    assert primary['H1_statistical_joint_verdict'] == 'contradicted'


def test_boundaries_are_unresolved_not_equivalence():
    assert report.verdict({'low': 0., 'high': .01}, positive=True) == 'unresolved'
    assert report.verdict({'low': -.01, 'high': 0.}, positive=False) == 'unresolved'
    assert report.verdict({'low': -.01, 'high': .01}, positive=True) == 'unresolved'
