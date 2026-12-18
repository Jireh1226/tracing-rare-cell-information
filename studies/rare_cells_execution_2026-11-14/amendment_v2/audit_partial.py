"""Audit and plot the partial-correlation boundary without selecting levels."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from common import digest, guard, now, save
from integrate_results import ci
from partial_correlation import generated, validate


def main(root):
    out = root / 'amendment_v2/partial_correlation'
    result = json.loads((out / 'SUMMARY.json').read_text())
    lock = json.loads((out / 'lock.json').read_text())
    for name, expected in lock['sources'].items():
        p = root / ('scripts' if name in ['study_core.py', 'train_ae.py'] else 'amendment_v2') / name
        assert digest(p) == expected
    assert result['fits'] == 90 and len(result['records']) == 180
    assert len({(r['seed'], r['fraction'], r['condition'], r['relu'], r['checkpoint']) for r in result['records']}) == 180
    rows = []
    for r in result['records']:
        folder = out / 'fits' / f"s{r['seed']}_fraction{r['fraction']:g}_{r['condition']}_{'relu' if r['relu'] else 'linear'}"
        p = folder / ('selected.npz' if r['checkpoint'] == 'selected' else 'checkpoint_0400.npz')
        a = np.load(p)
        x = generated(r['seed'], r['fraction'])['test'].astype(float)
        W, b = a['W'].astype(float), a['b'].astype(float)
        pred = x @ W.T @ W + b
        if r['relu']:
            pred = np.maximum(pred, 0)
        skill = 1 - np.square(pred-x).mean(0) / np.square(x-.025).mean(0)
        np.testing.assert_allclose(skill, r['retention'], rtol=1e-10, atol=1e-12)
        rows.append({k: r[k] for k in ['seed', 'fraction', 'condition', 'relu', 'checkpoint']} |
            {'correlation': np.mean([r['correlations']['test'][0][1], r['correlations']['test'][0][2]]),
             'R': r['retention'][0], 'D': r['D'][0]})
    df = pd.DataFrame(rows)
    df.to_csv(out / 'target_metrics.csv', index=False)
    means = []
    for key, g in df[df.checkpoint == '400'].groupby(['fraction', 'relu', 'condition']):
        means.append(dict(zip(['fraction', 'relu', 'condition'], key)) |
            {'correlation': float(g.correlation.mean()), 'R': ci(g.R), 'D': ci(g.D)})
    # Endpoint controls are shown with their observed correlations. They used
    # different random permutations, rather than the partial grid's nesting.
    endpoints = json.loads((root/'amendment_v2/synthetic/SUMMARY.json').read_text())['records']
    from run_synthetic import generated as endpoints_generated
    extra = []
    for r in endpoints:
        if r['width'] != 8 or r['checkpoint'] != '400' or r['regime'] not in ['matched_marginals', 'correlated']:
            continue
        x = endpoints_generated(r['seed'], r['regime'])['test']
        corr = np.corrcoef(x[:, :3].T)
        extra.append({'seed': r['seed'], 'fraction': 0. if r['regime']=='matched_marginals' else 1.,
            'condition': r['condition'], 'relu': r['relu'], 'checkpoint': '400',
            'correlation': np.mean([corr[0,1], corr[0,2]]), 'R': r['retention'][0], 'D': r['D'][0]})
    plot = pd.concat([df[df.checkpoint=='400'], pd.DataFrame(extra)], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, relu in zip(axes, [False, True]):
        for condition, label, color in [('high','5%','#234f70'), ('low','0.5%','#a35b2a'), ('weighted','0.5% weighted','#54824b')]:
            g = plot[(plot.relu==relu)&(plot.condition==condition)]
            values = [(float(z.correlation.mean()), ci(z.R)) for _, z in g.groupby('fraction')]
            ax.errorbar([x for x,c in values], [c['mean'] for x,c in values],
                yerr=np.array([[c['mean']-c['lower'] for x,c in values],[c['upper']-c['mean'] for x,c in values]]),
                marker='o', ms=4, label=label, color=color, capsize=2)
        ax.axhline(0,color='gray',lw=.7)
        ax.set_title('ReLU decoder' if relu else 'Linear decoder')
        ax.set_xlabel('Observed target-neighbor correlation')
    axes[0].set_ylabel('Target reconstruction skill')
    axes[1].legend(fontsize=8)
    fig.suptitle('Partial correlation boundary at width 8 and epoch 400')
    fig.tight_layout()
    fig.savefig(out/'partial_correlation.png',dpi=160)
    fig.savefig(out/'partial_correlation.pdf')
    plt.close(fig)
    save(out/'AUDIT.json',{'status':'passed','utc':now(),'generator_checks':validate(),
        'records_recomputed':180,'source_hashes_verified':len(lock['sources']), 'epoch400':means,
        'summary_sha256':digest(out/'SUMMARY.json'), 'audit_script_sha256':digest(__file__)})
    print(json.dumps({'status':'passed','records':180,'fits':90}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=1):main(guard(a.root))
