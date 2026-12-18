"""Step 1 summary. Recomputes every reported metric from the saved predictions (no fitting) and tabulates them."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

HERE = Path('/work/rare-cell-study/robustness_extension_2026-11-19/step1_marker_input')
OUT = HERE / 'output'
GDT = ['TRGV9', 'TRDV2', 'TRDC']
ARMS = ['intact', 'removed_own', 'removed_all_three']


def donor_stats(a, b):
    err = b - a
    det = a > 0
    c = lambda u, v: float(np.corrcoef(u, v)[0, 1]) if len(u) > 2 and min(u.std(), v.std()) > 1e-10 else None
    return {'mse': float(np.mean(err ** 2)), 'offset2': float(np.mean(err) ** 2), 'centered_error': float(np.var(err)), 'correlation': c(a, b),
            'detection_auc': float(roc_auc_score(det, b)) if 0 < det.sum() < len(det) else None,
            'detected_mse': float(np.mean(err[det] ** 2)), 'detected_correlation': c(a[det], b[det]), 'n': int(len(a)), 'n_detected': int(det.sum())}


def main():
    rows, checks, maxdiff = [], [], 0.
    for f in range(4):
        tg = np.load(OUT / f'fold{f}/targets.npz')
        y, d, t = tg['test'], tg['test_donors'], tg['test_target']
        saved = json.loads((OUT / f'fold{f}/RESULTS.json').read_text())
        audit = json.loads((OUT / f'fold{f}/AUDIT.json').read_text())
        assert audit['status'] == 'passed'
        for rec in saved:
            p = np.load(OUT / f'fold{f}/{rec["model"]}_{rec["condition"]}_predictions.npz')
            checks.append({'fold': f, 'model': rec['model'], 'condition': rec['condition'], **rec['checks']})
            for j, g in enumerate(GDT):
                for donor in np.unique(d[t]):
                    k = (d == donor) & t
                    row = {'fold': f, 'model': rec['model'], 'condition': rec['condition'], 'marker': g, 'donor': str(donor),
                           'column_norm': rec['markers'][g]['column_norm'],
                           'reference_mse': float(np.mean((tg['reference_target_mean'][j] - y[k, j]) ** 2)),
                           'detected_reference_mse': float(np.mean((tg['reference_detected_target_mean'][j] - y[k, j][y[k, j] > 0]) ** 2))}
                    for arm in ARMS:
                        s = donor_stats(y[k, j], p[f'{g}_{arm}'][k])
                        old = next(r for r in rec['markers'][g]['arms'][arm]['donors'] if r['donor'] == str(donor))
                        maxdiff = max(maxdiff, abs(s['mse'] - old['mse']), abs((s['correlation'] or 0) - (old['correlation'] or 0)))
                        row[arm] = s
                        row[arm]['alpha'] = rec['markers'][g]['arms'][arm]['selection']['alpha']
                    rows.append(row)
    assert maxdiff < 1e-9, maxdiff

    def mean(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    table = []
    for model in ['pca', 'relu']:
        for cond in ['low', 'weighted']:
            for g in GDT:
                these = [r for r in rows if (r['model'], r['condition'], r['marker']) == (model, cond, g)]
                assert len(these) == 8
                entry = {'model': model, 'condition': cond, 'marker': g, 'donors': 8,
                         'column_norm_by_fold': [float(np.mean([r['column_norm'] for r in these if r['fold'] == f])) for f in range(4)],
                         'reference_mse': mean([r['reference_mse'] for r in these]),
                         'detected_reference_mse': mean([r['detected_reference_mse'] for r in these])}
                for arm in ARMS:
                    entry[arm] = {k: mean([r[arm][k] for r in these]) for k in ['mse', 'offset2', 'centered_error', 'correlation', 'detection_auc', 'detected_mse', 'detected_correlation']}
                    entry[arm]['by_fold'] = {k: [mean([r[arm][k] for r in these if r['fold'] == f]) for f in range(4)] for k in ['mse', 'correlation', 'detection_auc', 'detected_correlation']}
                    entry[arm]['alphas'] = [next(r[arm]['alpha'] for r in these if r['fold'] == f) for f in range(4)]
                for arm in ARMS[1:]:
                    diffs = {k: [(r['intact'][k] - r[arm][k]) if (r['intact'][k] is not None and r[arm][k] is not None) else None for r in these]
                             for k in ['mse', 'correlation', 'detection_auc', 'detected_correlation']}
                    entry['intact_minus_' + arm] = {k: {'mean': mean(v), 'per_donor': v, 'donors_positive': int(sum(x is not None and x > 0 for x in v)),
                                                        'donors_negative': int(sum(x is not None and x < 0 for x in v))} for k, v in diffs.items()}
                table.append(entry)
    result = {'status': 'passed', 'representations': 16, 'markers': 3, 'ridge_fits': {'removed_own': 48, 'matched_intact': 48, 'removed_all_three': 48, 'joint_reproduction': 16},
              'max_metric_replay_difference': maxdiff, 'pre_fit_checks': checks, 'table': table, 'donor_rows': rows}
    (HERE / 'SUMMARY.json').write_text(json.dumps(result, indent=1) + '\n')
    print('checks: max code diff %.2e, max identity error %.2e (max |z| %.1f), replay diff %.2e' % (
        max(c['max_abs_code_difference_from_saved'] for c in checks), max(c['max_abs_identity_error'] for c in checks),
        max(c['max_abs_code_value'] for c in checks), maxdiff))
    fmt = lambda v: ' n/a ' if v is None else '%6.3f' % v
    for e in table:
        print('%-5s %-8s %-5s | corr %s -> %s (all3 %s) %d/8 down | AUC %s -> %s | detected corr %s -> %s | MSE %6.2f -> %6.2f ref %5.2f | offset2 %6.2f -> %6.2f centred %5.2f -> %5.2f | norm %s' % (
            e['model'], e['condition'], e['marker'], fmt(e['intact']['correlation']), fmt(e['removed_own']['correlation']), fmt(e['removed_all_three']['correlation']),
            e['intact_minus_removed_own']['correlation']['donors_positive'], fmt(e['intact']['detection_auc']), fmt(e['removed_own']['detection_auc']),
            fmt(e['intact']['detected_correlation']), fmt(e['removed_own']['detected_correlation']), e['intact']['mse'], e['removed_own']['mse'], e['reference_mse'],
            e['intact']['offset2'], e['removed_own']['offset2'], e['intact']['centered_error'], e['removed_own']['centered_error'],
            ' '.join('%.2f' % v for v in e['column_norm_by_fold'])))


if __name__ == '__main__':
    main()
