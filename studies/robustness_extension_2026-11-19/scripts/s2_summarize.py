"""Step 2 summary. Reads the saved per-run results (no fitting) and tabulates conditions and paired contrasts.

Usage: s2_summarize.py TARGET
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/work/rare-cell-study')
HERE = ROOT / 'robustness_extension_2026-11-19/step2_rarity'
REVIEW = ROOT / 'claude_review_20261118/out'
PRIMARY = {'gdT': 'TRDC', 'MAIT': 'SLC4A10'}
CONTRASTS = [('B', 'A', 'share at fixed count (140 cells): 5% - 0.5%'),
             ('A', 'C', 'count at fixed share 0.5%: 140 - 50'),
             ('E', 'B', 'count at fixed share 5%: 500 - 140'),
             ('E', 'C', 'count and share together at 10,000 cells: 500 - 50'),
             ('AW', 'A', 'loss weighting, 140 cells'),
             ('CW', 'C', 'loss weighting, 50 cells'),
             ('B', 'AW', 'background 2,660 - 27,860 at fixed cells and 5% loss share')]


def metrics(r, marker):
    m = r['markers'][marker]
    three = list(r['markers'].values())
    return {'AP': r['target']['AP'], 'AP_markers_removed': r['target_markers_removed']['AP'], 'AP_control_population': r['control_population']['AP'],
            'decoder_marker_mse_3': float(np.mean([x['original_decoder']['mse'] for x in three])),
            'decoder_mse': m['original_decoder']['mse'], 'decoder_offset2': m['original_decoder']['offset2'], 'decoder_centered': m['original_decoder']['centered_error'],
            'ridge_marker_mse_3': float(np.mean([x['ridge_intact']['mse'] for x in three])),
            'ridge_mse': m['ridge_intact']['mse'], 'ridge_corr': m['ridge_intact']['correlation'], 'ridge_auc': m['ridge_intact']['detection_auc'],
            'ridge_corr_own_removed': m['ridge_own_removed']['correlation'], 'ridge_auc_own_removed': m['ridge_own_removed']['detection_auc'],
            'reference_mse': m['ridge_intact']['reference_mse_target_mean'], 'column_norm': m['column_norm'],
            'leverage_sum': r['target_cell_leverage_sum'], 'eigenvalue_50': r['eigenvalue_50'], 'between_group_variance': r['between_group_variance_at_loss_share'],
            'cell_mse_other': r['whole_cell_mse']['test_other_sample'], 'cell_mse_target': r['whole_cell_mse']['test_target']}


def main(target):
    marker = PRIMARY[target]
    runs = {}
    for p in sorted((HERE / 'output' / target).glob('fold*_draw*/RESULTS.json')):
        f, d = [int(v) for v in p.parent.name.replace('fold', '').split('_draw')]
        assert json.loads((p.parent / 'AUDIT.json').read_text())['status'] == 'passed'
        for r in json.loads(p.read_text()):
            runs[(f, d, r['condition'], r['representation'])] = r
    folds = sorted({k[0] for k in runs})
    draws = sorted({k[1] for k in runs})
    reps = ['pca', 'relu_matched_presentations', 'relu_400_epochs']
    out = {'target': target, 'primary_marker': marker, 'folds': folds, 'draws': draws, 'runs': len(runs), 'conditions': {}, 'contrasts': {}, 'donor_AP': {}}

    def get(f, d, cond, rep):
        if rep == 'relu_400_epochs' and (f, d, cond, rep) not in runs:
            rep = 'relu_matched_presentations'       # A and AW: 400 epochs is the matched-presentation checkpoint
        return runs[(f, d, cond, rep)]
    keys = None
    for rep in reps:
        for cond in ['A', 'AW', 'B', 'C', 'CW', 'E']:
            vals = {(f, d): metrics(get(f, d, cond, rep), marker) for f in folds for d in draws}
            keys = list(next(iter(vals.values())))
            out['conditions'][f'{rep}|{cond}'] = {k: {'by_fold': [float(np.mean([vals[(f, d)][k] for d in draws if vals[(f, d)][k] is not None])) for f in folds],
                                                    'mean': float(np.mean([np.mean([vals[(f, d)][k] for d in draws if vals[(f, d)][k] is not None]) for f in folds]))} for k in keys}
        for a, b, label in CONTRASTS:
            diff = {(f, d): {k: (metrics(get(f, d, a, rep), marker)[k] - metrics(get(f, d, b, rep), marker)[k]) for k in keys
                             if metrics(get(f, d, a, rep), marker)[k] is not None and metrics(get(f, d, b, rep), marker)[k] is not None} for f in folds for d in draws}
            ent = {'label': label}
            for k in keys:
                v = [diff[(f, d)].get(k) for f in folds for d in draws]
                v = [x for x in v if x is not None]
                bf = [float(np.mean([diff[(f, d)][k] for d in draws if k in diff[(f, d)]])) for f in folds]
                ent[k] = {'mean_of_fold_means': float(np.mean(bf)), 'by_fold': bf, 'all': v, 'positive': int(sum(x > 0 for x in v)), 'negative': int(sum(x < 0 for x in v)),
                          'folds_positive': int(sum(x > 0 for x in bf))}
            out['contrasts'][f'{rep}|{a}-{b}'] = ent
            # per test donor, mean over draws
            donors = {}
            for f in folds:
                for dn in get(f, draws[0], a, rep)['target']['by_donor']:
                    donors[dn] = float(np.mean([get(f, d, a, rep)['target']['by_donor'][dn]['AP'] - get(f, d, b, rep)['target']['by_donor'][dn]['AP'] for d in draws]))
            out['donor_AP'][f'{rep}|{a}-{b}'] = donors
    if target == 'gdT' and 0 in draws:      # reproduction of the 140-cell follow-up by draw 0
        rep_check = []
        for f in folds:
            pca = {r['condition']: r for r in json.loads((REVIEW / f'F_weighted_large_pca_fold{f}.json').read_text())}
            relu = {r['condition']: r for r in json.loads((REVIEW / f'F_weighted_large_relu_fold{f}.json').read_text())}
            for cond, old in [('A', 'low'), ('AW', 'weighted')]:
                new_p, new_r = metrics(get(f, 0, cond, 'pca'), marker), metrics(get(f, 0, cond, 'relu_matched_presentations'), marker)
                rep_check.append({'fold': f, 'condition': cond,
                                  'pca_AP': [float(np.mean([v['AP'] for v in pca[old]['readout']['test'].values()])), new_p['AP']],
                                  'pca_decoder_mse': [pca[old]['errors_linear']['test_target']['marker_mse'], new_p['decoder_marker_mse_3']],
                                  'relu_AP': [float(np.mean([v['AP'] for v in relu[old]['curve'][-1]['readout']['test'].values()])), new_r['AP']],
                                  'relu_decoder_mse': [relu[old]['curve'][-1]['errors']['test_target']['marker_mse'], new_r['decoder_marker_mse_3']]})
        out['reproduction_of_140_cell_followup'] = rep_check
        print('reproduction (old, new):')
        for r in rep_check:
            print('  ', r)
    (HERE / f'SUMMARY_{target}.json').write_text(json.dumps(out, indent=1) + '\n')
    show = ['AP', 'AP_markers_removed', 'AP_control_population', 'decoder_marker_mse_3', 'ridge_corr', 'ridge_corr_own_removed', 'ridge_auc', 'column_norm', 'leverage_sum', 'eigenvalue_50', 'cell_mse_other']
    for rep in reps:
        print('\n==', target, rep, '| means over', len(folds), 'folds x', len(draws), 'draws')
        print('%-4s' % 'cond', ' '.join('%22s' % k for k in show))
        for cond in ['E', 'B', 'AW', 'CW', 'A', 'C']:
            c = out['conditions'][f'{rep}|{cond}']
            print('%-4s' % cond, ' '.join('%22.3f' % c[k]['mean'] for k in show))
        for a, b, label in CONTRASTS:
            c = out['contrasts'][f'{rep}|{a}-{b}']
            print('  %-62s' % label, ' | '.join('%s %+.3f (%d/%d up; folds %s)' % (k, c[k]['mean_of_fold_means'], c[k]['positive'], len(c[k]['all']), ' '.join('%+.3f' % v for v in c[k]['by_fold']))
                                                for k in ['AP', 'decoder_marker_mse_3', 'ridge_corr']))


if __name__ == '__main__':
    main(sys.argv[1])
