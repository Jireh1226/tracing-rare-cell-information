"""Figures from completed selection/reference runs, not biological hypotheses."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_raw_cache import ROOT, save_json, sha256


def main():
    assert Path.cwd().resolve() == ROOT
    out = ROOT/'results/completed_checks_v2'
    out.mkdir(exist_ok=False)
    selection_path = ROOT/'results/width_selection_v1/SUMMARY.json'
    synthetic_path = ROOT/'results/synthetic_reference_v1/SUMMARY.json'
    selection = json.loads(selection_path.read_text())
    synthetic = json.loads(synthetic_path.read_text())
    assert selection['status'] == 'passed' and synthetic['status'] == 'complete'
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), constrained_layout=True)
    rows = []
    for ax, fold in zip(axes, selection['folds']):
        widths = sorted(map(int, fold['E']))
        errors = np.array([fold['E'][str(d)] for d in widths])
        gain = (fold['E0']-errors)/(fold['E0']-errors.min())
        ax.plot(widths, gain, 'o-', color='#264f73', markersize=4)
        ax.axhline(.5, color='.45', linestyle='--', linewidth=1, label='Primary: 50%')
        ax.axhline(.9, color='.45', linestyle=':', linewidth=1.4, label='Sensitivity: 90%')
        ax.set_xscale('log', base=2)
        ax.set_xticks(widths, [str(d) for d in widths])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel('Embedding width')
        ax.set_title(f"Donor fold {fold['fold']+1}")
        ax.grid(axis='y', alpha=.15)
        for width, error, fraction in zip(widths, errors, gain):
            rows.append({'fold': fold['fold'], 'width': width, 'mean_validation_MSE': error,
                         'fraction_of_best_observed_improvement': fraction,
                         'selected_primary': width == fold['selected_widths'][0],
                         'selected_sensitivity': width == fold['selected_widths'][1]})
    axes[0].set_ylabel('Validation MSE gain\n(relative to best in the grid)')
    axes[-1].legend(loc='lower right', fontsize=8)
    fig.suptitle('Width selection uses validation donors only', fontsize=12)
    fig.savefig(out/'width_selection.png', dpi=180)
    fig.savefig(out/'width_selection.pdf')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'width_selection.csv', index=False)

    conditions = [(8, 'high'), (8, 'low'), (32, 'high'), (32, 'low')]
    labels = ['d=8\n5%', 'd=8\n0.5%', 'd=32\n5%', 'd=32\n0.5%']
    measures = [('dimensionality', 'Target feature dimensionality'),
                ('retention', 'Target reconstruction\n(1 − MSE / mean-predictor MSE)'),
                ('removal', 'Cross-term removal effect\n(active-target MSE change)')]
    points = []
    for r in synthetic['records']:
        points.append({'width': r['width'], 'condition': r['condition'], 'seed': r['seed'],
            'dimensionality': r['feature_dimensionalities'][0],
            'retention': r['target_retention_skill'],
            'removal': r['cross_term_removed_minus_intact_mse_active']})
    frame = pd.DataFrame(points)
    frame.to_csv(out/'synthetic_diagnostics.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), constrained_layout=True)
    for ax, (key, label) in zip(axes, measures):
        for i, (width, condition) in enumerate(conditions):
            values = frame[(frame.width == width) & (frame.condition == condition)].sort_values('seed')[key].to_numpy()
            assert len(values) == 5
            ax.scatter(i+np.linspace(-.10, .10, 5), values, color='.5', s=18, alpha=.8,
                       label='Individual seeds' if i == 0 else None)
            ax.plot([i-.18, i+.18], [values.mean()]*2, color='#264f73', linewidth=2,
                    label='Mean' if i == 0 else None)
        ax.axhline(0, color='.5', linewidth=.7)
        ax.set_xticks(range(4), labels)
        ax.set_ylabel(label)
        ax.grid(axis='y', alpha=.15)
    axes[2].set_title('Active target examples only', fontsize=10)
    axes[0].legend(loc='upper left', fontsize=8)
    fig.suptitle('Synthetic measurement checks: five seeds, no biological conclusions', fontsize=12)
    fig.savefig(out/'synthetic_diagnostics.png', dpi=180)
    fig.savefig(out/'synthetic_diagnostics.pdf')
    plt.close(fig)
    save_json(out/'MANIFEST.json', {'status': 'complete',
        'selection_sha256': sha256(selection_path), 'synthetic_sha256': sha256(synthetic_path),
        'script_sha256': sha256(Path(__file__)),
        'interpretation': 'selection percentages are relative to the tested grid; points show individual seeds, bars their means; negative removal effects mean removal reduced error'})


if __name__ == '__main__':
    main()
