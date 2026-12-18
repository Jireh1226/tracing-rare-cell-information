"""Plot the specified all-gene diagnostic; no new statistical fits."""
import csv
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(HERE/'plot_cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    out = HERE/'output'
    paths = [out/'all_gene_relationship.png', out/'association_intervals.png']
    # These two derived figures may be regenerated after layout corrections.
    # Source tables and numerical results are never changed here.
    with (out/'gene_mean_changes.csv').open() as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((out/'SUMMARY.json').read_text())
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.3), sharex='col', sharey='row')
    for fold in range(3):
        part = [r for r in rows if int(r['fold']) == fold]
        nonpanel = [r for r in part if r['eligible'].lower() == 'true']
        markers = [r for r in part if r['panel_member'].lower() == 'true']
        for row, (metric, label) in enumerate([
                ('D_change', 'Change in dimensionality D'),
                ('leverage_change', 'Change in coordinate leverage')]):
            ax = axes[row, fold]
            ax.axhline(0, color='#b5b5b5', lw=.8)
            ax.axvline(0, color='#d0d0d0', lw=.8)
            ax.scatter([100*float(r['exposure']) for r in nonpanel],
                       [float(r[metric]) for r in nonpanel],
                       s=8, alpha=.32, color='#276b91', edgecolors='none',
                       label='Nonpanel genes')
            ax.scatter([100*float(r['exposure']) for r in markers],
                       [float(r[metric]) for r in markers],
                       s=19, color='#bc7329', marker='x', lw=.8,
                       label='Original markers')
            for r in markers:
                if r['symbol'] in {'CLEC10A', 'CD1C'}:
                    is_cd1c = r['symbol'] == 'CD1C'
                    ax.annotate(r['symbol'], (100*float(r['exposure']), float(r[metric])),
                                xytext=(-4 if is_cd1c else 4, 5),
                                ha='right' if is_cd1c else 'left',
                                textcoords='offset points', fontsize=8)
            if fold == 0:
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f'Fold {fold + 1}')
            else:
                ax.set_xlabel('Loss of training-mixture variance (%)')
    axes[0, 0].legend(frameon=False, fontsize=8, loc='best')
    fig.suptitle('Gene exposure and response to rarity', fontsize=16)
    fig.text(.5, .025,
             'Points show gene-wise means over 40 paired seeds; changes are 0.5% minus 5% cDC2 share.\n'
             'The association test excludes every original marker ID. Genes are not independent replicates.',
             ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .95))
    fig.savefig(paths[0], dpi=170)
    plt.close(fig)

    specs = [('D_change', 'raw', 'Dimensionality: primary'),
             ('D_change', 'partial_rank', 'Dimensionality: adjusted'),
             ('leverage_change', 'raw', 'Leverage: descriptive'),
             ('leverage_change', 'partial_rank', 'Leverage: adjusted')]
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    for i, (metric, method, label) in enumerate(specs):
        r = next(r for r in summary['summaries'] if r['metric']==metric
                 and r['method']==method and r['fold']=='pooled')
        if not r['defined']:
            ax.text(0, i, 'Undefined', va='center')
            continue
        color = '#276b91' if i==0 else '#606060'
        ax.errorbar(r['mean'], i,
                    xerr=[[r['mean']-r['lower']], [r['upper']-r['mean']]],
                    fmt='o', color=color, capsize=4, markersize=6)
    ax.axvline(0, color='#999999', lw=.8)
    ax.set_yticks(np.arange(4), [s[2] for s in specs])
    ax.invert_yaxis()
    ax.set_xlabel('Exposure–change rank association')
    ax.set_title('All-gene association and the prespecified sensitivity')
    fig.text(.5, .015,
             '95% intervals over 40 equal-fold seed summaries, conditional on this cohort.\n'
             'Adjustment uses training variance, mean expression and separate historical geometry.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .1, 1, 1))
    fig.savefig(paths[1], dpi=170)
    plt.close(fig)
    print('\n'.join(str(p) for p in paths))


if __name__ == '__main__':
    main()
