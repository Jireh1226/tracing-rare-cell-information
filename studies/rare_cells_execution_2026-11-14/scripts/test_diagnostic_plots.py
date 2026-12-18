import numpy as np
import pandas as pd
import pytest

from plot_planned_diagnostics import render, trajectory_seed_table


def fixture():
    return [{'model':'relu', 'width_role':'primary', 'condition':'low', 'seed':s,
             'fold':f, 'epoch':e, 'A':.1*f+.01*s, 'marker_norm':[1.,3.],
             'gene_norm_median':2.} for s in range(5) for f in range(3) for e in [0,25]]


def test_trajectory_aggregation_keeps_five_seed_units():
    table = trajectory_seed_table(fixture())
    assert len(table) == 10
    np.testing.assert_allclose(table[table.epoch==0].sort_values('seed').A,
                               [.1,.11,.12,.13,.14], atol=1e-14)
    np.testing.assert_allclose(table.relative_marker_norm, 1.)


def test_incomplete_trajectory_fold_is_rejected():
    with pytest.raises(AssertionError):
        trajectory_seed_table(fixture()[1:])


def rendering_fixture():
    """Artificial values solely for exercising plot layout; no biological data."""
    rows, records = [], []
    for model, role in [('relu', 'primary'), ('relu', 'sensitivity'), ('linear', 'primary')]:
        for condition in ['high', 'low', 'weighted']:
            for seed in range(5):
                row = dict(model=model, width_role=role, condition=condition, seed=seed,
                           A=.12+.002*seed, retention_score=.3+.01*seed,
                           AP_minus_shuffle=.2+.004*seed)
                for group in ['target_markers', 'reference_markers', 'remaining_genes']:
                    for kind in ['removed_minus_intact_mse', 'mean_replaced_minus_intact_mse']:
                        row[f'{group}_{kind}'] = -.02+.01*seed
                rows.append(row)
                for fold in range(3):
                    for epoch in [0, 25, 50, 100, 200, 400]:
                        records.append(dict(model=model, width_role=role, condition=condition,
                            seed=seed, fold=fold, epoch=epoch, A=.12+.002*seed+.001*fold,
                            marker_norm=[1.+epoch/400, 2.+epoch/400], gene_norm_median=2.))
    return pd.DataFrame(rows), records


def test_all_diagnostic_figures_render(tmp_path):
    seed, records = rendering_fixture()
    render(seed, records, tmp_path)
    for name in ['network_trajectories', 'matched_linear_control', 'cross_term_interventions']:
        assert (tmp_path/f'{name}.png').read_bytes().startswith(b'\x89PNG')
        assert (tmp_path/f'{name}.pdf').read_bytes().startswith(b'%PDF')
        assert (tmp_path/f'{name}.png').stat().st_size > 20000
        assert (tmp_path/f'{name}_caption.txt').read_text().strip()
    table = pd.read_csv(tmp_path/'trajectory_seed_summaries.csv')
    assert len(table) == 3*3*5*6
