"""Render the predeclared network-tracing and control measurements.

Only consumes completed analysis artifacts. No model fitting or result-selected
genes, donors, epochs, cutoffs or conditions.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_raw_cache import ROOT, save_json, sha256
from summarize_results import interval


CONDITIONS = ['high', 'low', 'weighted']
LABELS = {'high':'5% training share', 'low':'0.5% training share',
          'weighted':'0.5%, loss reweighted'}
COLORS = {'high':'#27648c', 'low':'#b45a27', 'weighted':'#43835a'}


def trajectory_seed_table(records):
    rows = []
    for r in records:
        scale = r['gene_norm_median']
        assert scale > 0
        rows.append({k:r[k] for k in ['model','width_role','condition','seed','fold','epoch']} |
                    {'A':r['A'], 'relative_marker_norm':float(np.median(r['marker_norm'])/scale)})
    frame = pd.DataFrame(rows)
    keys = ['model','width_role','condition','seed','epoch']
    assert (frame.groupby(keys).fold.nunique() == 3).all()
    assert (frame.groupby(keys).size() == 3).all()
    return frame.groupby(keys)[['A','relative_marker_norm']].mean().reset_index()


def save_figure(fig, out, name, caption):
    fig.savefig(out/f'{name}.png', dpi=180, bbox_inches='tight')
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
    plt.close(fig)
    (out/f'{name}_caption.txt').write_text(caption+'\n')


def render(seed, trajectories, out):
    trace = trajectory_seed_table(trajectories)
    trace.to_csv(out/'trajectory_seed_summaries.csv', index=False)
    fig, axes = plt.subplots(2,2, figsize=(10,7), constrained_layout=True)
    for ri, role in enumerate(['primary','sensitivity']):
        for ci, (metric,label) in enumerate([('A','Marker dimensionality A'),
                                            ('relative_marker_norm','Marker norm / median gene norm')]):
            ax = axes[ri,ci]
            for condition in CONDITIONS:
                subset = trace[(trace.model=='relu') & (trace.width_role==role) &
                               (trace.condition==condition)]
                epochs = sorted(subset.epoch.unique())
                measured = [interval(subset[subset.epoch==epoch].sort_values('seed')[metric])
                            for epoch in epochs]
                ax.plot(epochs, [v['mean'] for v in measured], 'o-', color=COLORS[condition],
                        label=LABELS[condition], markersize=3)
                ax.fill_between(epochs, [v['low'] for v in measured], [v['high'] for v in measured],
                                color=COLORS[condition], alpha=.13)
            ax.set_title(f'{role.capitalize()} width')
            ax.set_xlabel('Training epoch')
            ax.set_ylabel(label)
            ax.grid(axis='y', alpha=.2)
    axes[0,0].legend(fontsize=8)
    save_figure(fig, out, 'network_trajectories',
        'Saved checkpoints of the ReLU model. Geometry is averaged equally over folds for each seed; '
        'bands are pointwise five-seed t-intervals conditional on the observed donors. '
        'Norms and dimensionality describe different aspects of allocation. These curves do not '
        'select the validation checkpoint or prove independent biological superposition.')

    fig, axes = plt.subplots(1,3, figsize=(12,3.8), constrained_layout=True)
    metrics = [('A','Marker dimensionality A'), ('retention_score','Relative marker-MSE improvement'),
               ('AP_minus_shuffle','MLP AP minus shuffled-label reference')]
    for ax,(metric,label) in zip(axes,metrics):
        for model, offset, color, label_model in [('linear',-.08,'#777777','Linear decoder'),
                                                  ('relu',.08,'#27648c','ReLU decoder')]:
            subset = seed[(seed.model==model)&(seed.width_role=='primary')]
            measured = [interval(subset[subset.condition==c].sort_values('seed')[metric]) for c in CONDITIONS]
            mean = np.array([v['mean'] for v in measured])
            error = np.array([[v['mean']-v['low'] for v in measured],
                              [v['high']-v['mean'] for v in measured]])
            ax.errorbar(np.arange(3)+offset, mean, yerr=error, fmt='o', capsize=3,
                        color=color, label=label_model)
        ax.set_xticks(range(3), ['5%','0.5%','0.5% weighted'], rotation=12)
        ax.set_ylabel(label)
        if metric != 'A':
            ax.axhline(0, color='#777777', lw=.8, linestyle=':')
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=8)
    save_figure(fig, out, 'matched_linear_control',
        'Matched trained linear and ReLU decoders at the primary width. Geometry averages folds; '
        'retention averages test donors equally before the five-seed interval. These are the '
        'planned control measurements, not an additional success criterion. A method difference '
        'alone does not distinguish superposition from correlated-gene pooling.')

    fig, axes = plt.subplots(1,2, figsize=(11,4.2), constrained_layout=True)
    groups = ['target_markers','reference_markers','remaining_genes']
    names = ['cDC2 markers','Pre-cDC markers','Remaining genes']
    subset = seed[(seed.model=='relu')&(seed.width_role=='primary')]
    for ax, kind, title in zip(axes, ['removed_minus_intact_mse','mean_replaced_minus_intact_mse'],
                              ['Remove off-diagonal contributions','Replace with training-mean contributions']):
        for index, condition in enumerate(CONDITIONS):
            values = subset[subset.condition==condition].sort_values('seed')
            measured = [interval(values[f'{group}_{kind}']) for group in groups]
            mean = np.array([v['mean'] for v in measured])
            error = np.array([[v['mean']-v['low'] for v in measured],
                              [v['high']-v['mean'] for v in measured]])
            ax.errorbar(np.arange(3)+.18*(index-1), mean, yerr=error, fmt='o', capsize=3,
                        color=COLORS[condition], label=LABELS[condition])
        ax.axhline(0, color='#777777', lw=.8, linestyle=':')
        ax.set_xticks(range(3), names, rotation=12)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel('Change in MSE / mean-predictor MSE')
        ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=8)
    save_figure(fig, out, 'cross_term_interventions',
        'Decoder interventions at the primary width, holding the inputs, learned weights, bias '
        'and diagonal terms fixed. Positive values mean the removed contributions helped marker '
        'reconstruction; negative values mean they harmed it. Effects are donor-equal seed means '
        'with five-seed intervals, scaled by each donor\'s mean-predictor error. They do not alone '
        'identify independent biological factors or a training-time causal mechanism.')


def main():
    assert Path.cwd().resolve() == ROOT
    analysis = ROOT/'results/analysis_v1'
    diagnostics = ROOT/'results/diagnostics_v1'
    assert json.loads((diagnostics/'SUMMARY.json').read_text())['status'] == 'complete'
    out = ROOT/'results/planned_diagnostic_figures_v1'
    out.mkdir(exist_ok=False)
    seed_path = analysis/'seed_summaries.csv'
    trajectory_path = diagnostics/'checkpoint_trajectories.json'
    seed = pd.read_csv(seed_path)
    trajectories = json.loads(trajectory_path.read_text())
    render(seed, trajectories, out)
    save_json(out/'MANIFEST.json', {'status':'complete', 'script_sha256':sha256(Path(__file__)),
        'seed_summary_sha256':sha256(seed_path), 'trajectories_sha256':sha256(trajectory_path),
        'outputs':{p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()},
        'scope':'visualizations of planned diagnostics only; no fitting, selection or new hypothesis test'})


if __name__ == '__main__':
    main()
