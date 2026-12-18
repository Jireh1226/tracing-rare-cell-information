"""Summarize existing fixed checkpoints, without choosing new checkpoints."""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REVIEW = HERE.parents[1] / 'claude_review_2026-11-18/results'
if not REVIEW.exists():
    REVIEW = HERE.parents[1] / 'claude_review_20261118/out'
rows = []
for f in range(4):
    data = json.loads((REVIEW / f'F_weighted_large_relu_fold{f}.json').read_text())
    for r in data:
        for c in r['curve']:
            e = c['errors']
            rows.append({'fold': f, 'condition': r['condition'], 'epoch': c['epoch'],
                         'AP': float(np.mean([v['AP'] for v in c['readout']['test'].values()])),
                         **{group + '_' + metric: e[group][metric]
                            for group in ['fitted_target', 'unseen_fitting_donor_target', 'validation_target', 'test_target']
                            for metric in ['marker_mse', 'cell_mse_all_genes']}})
means = []
for cond in ['low', 'weighted']:
    for epoch in [0, 100, 200, 400]:
        rr = [r for r in rows if r['condition'] == cond and r['epoch'] == epoch]
        means.append({'condition': cond, 'epoch': epoch,
                      **{k: float(np.mean([r[k] for r in rr])) for k in rr[0] if k not in ['fold', 'condition', 'epoch']}})
(HERE / 'TRAJECTORIES.json').write_text(json.dumps({'folds': rows, 'means': means}, indent=2) + '\n')
for r in means:
    print(r['condition'], r['epoch'], 'AP', round(r['AP'], 4), 'marker fitted/test',
          round(r['fitted_target_marker_mse'], 3), round(r['test_target_marker_mse'], 3))
