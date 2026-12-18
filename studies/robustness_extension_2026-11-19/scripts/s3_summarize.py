"""Step 3 summary. Applies the decision rule fixed in PROTOCOL_STEP3.md to the saved results. No fitting."""
import json
from math import comb
from pathlib import Path

import numpy as np

S3 = Path('/work/rare-cell-study/robustness_extension_2026-11-19/step3_cohort')
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
PANEL = ['TRGV9', 'TRDV2', 'TRDC']


def summary(values):
    v = np.asarray(values, float)
    n = len(v)
    half = T975[n - 1] * v.std(ddof=1) / np.sqrt(n) if n > 1 else float('nan')
    pos = int((v > 0).sum())
    return {'by_block': v.tolist(), 'mean': float(v.mean()), 'sd_between_blocks': float(v.std(ddof=1)) if n > 1 else None,
            't_interval_95': [float(v.mean() - half), float(v.mean() + half)], 'blocks_positive': pos, 'blocks_negative': int((v < 0).sum()),
            'sign_test_one_sided_p_positive': float(sum(comb(n, k) for k in range(pos, n + 1)) / 2 ** n),
            'sign_test_one_sided_p_negative': float(sum(comb(n, k) for k in range(int((v < 0).sum()), n + 1)) / 2 ** n)}


def main():
    runs = {}
    for p in sorted((S3 / 'output').glob('block*_draw*/RESULTS.json')):
        b, d = [int(v) for v in p.parent.name.replace('block', '').split('_draw')]
        audit = p.parent / 'AUDIT.json'
        if not audit.exists() or json.loads(audit.read_text())['status'] != 'passed':
            continue
        for r in json.loads(p.read_text()):
            runs[(b, d, r['condition'], r['representation'])] = r
    blocks = sorted({k[0] for k in runs})
    draws = {b: sorted({k[1] for k in runs if k[0] == b}) for b in blocks}
    out = {'blocks': blocks, 'draws_per_block': {str(b): draws[b] for b in blocks}, 'complete': len(blocks) == 8 and all(len(v) == 3 for v in draws.values())}

    def value(r, key):
        if key == 'AP':
            return r['target']['AP']
        if key == 'AP_markers_removed':
            return r['target_markers_removed']['AP']
        if key == 'AP_control':
            return r['control_population']['AP']
        if key in ('decoder_marker_mse', 'ridge_marker_mse'):
            return r['primary'][key]
        if key == 'decoder_fitted_mse':
            return r['decoder_error_by_cell_group']['fitted_target']['marker_mse']
        if key == 'decoder_unseen_same_donor_mse':
            return r['decoder_error_by_cell_group']['unseen_fitting_donor_target']['marker_mse']
        marker, arm, stat = key.split('|')
        return r['markers'][marker][arm][stat]
    keys = ['AP', 'AP_markers_removed', 'AP_control', 'decoder_marker_mse', 'ridge_marker_mse', 'decoder_fitted_mse', 'decoder_unseen_same_donor_mse']
    for g in PANEL:
        keys += [f'{g}|original_decoder|mse', f'{g}|original_decoder|offset2', f'{g}|original_decoder|centered_error', f'{g}|ridge_intact|correlation', f'{g}|ridge_own_removed|correlation',
                 f'{g}|ridge_intact|detection_auc', f'{g}|ridge_own_removed|detection_auc', f'{g}|ridge_intact|mse', f'{g}|ridge_intact|detected_correlation']
    keys = list(dict.fromkeys(keys))

    def block_mean(b, cond, rep, key):
        vals = [value(runs[(b, d, cond, rep)], key) for d in draws[b]]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else float('nan')
    out['levels'], out['weighted_minus_uniform'] = {}, {}
    for rep in ['pca', 'relu']:
        for cond in ['uniform', 'weighted']:
            out['levels'][f'{rep}|{cond}'] = {k: {'by_block': [block_mean(b, cond, rep, k) for b in blocks], 'mean': float(np.nanmean([block_mean(b, cond, rep, k) for b in blocks]))} for k in keys}
        out['weighted_minus_uniform'][rep] = {k: summary([block_mean(b, 'weighted', rep, k) - block_mean(b, 'uniform', rep, k) for b in blocks]) for k in keys}
        dec = np.array(out['weighted_minus_uniform'][rep]['decoder_marker_mse']['by_block'])
        rid = np.array(out['weighted_minus_uniform'][rep]['ridge_marker_mse']['by_block'])
        out['weighted_minus_uniform'][rep]['D_decoder_minus_ridge'] = summary(dec - rid)
        # sampling and training spread within a block (over draws), for D
        per_draw = {b: [(value(runs[(b, d, 'weighted', rep)], 'decoder_marker_mse') - value(runs[(b, d, 'uniform', rep)], 'decoder_marker_mse'))
                        - (value(runs[(b, d, 'weighted', rep)], 'ridge_marker_mse') - value(runs[(b, d, 'uniform', rep)], 'ridge_marker_mse')) for d in draws[b]] for b in blocks}
        out['weighted_minus_uniform'][rep]['D_by_block_and_draw'] = {str(b): v for b, v in per_draw.items()}
        out['weighted_minus_uniform'][rep]['D_sd_within_block_over_draws'] = float(np.mean([np.std(v, ddof=1) for v in per_draw.values() if len(v) > 1])) if any(len(v) > 1 for v in per_draw.values()) else None
        donors = {}
        for b in blocks:
            for dn in runs[(b, draws[b][0], 'uniform', rep)]['primary']['by_donor']:
                f = lambda cond, key: np.mean([runs[(b, d, cond, rep)]['primary']['by_donor'][dn][key] for d in draws[b]])
                donors[dn] = {'block': b, 'n': runs[(b, draws[b][0], 'uniform', rep)]['primary']['by_donor'][dn]['n'],
                              'D': float((f('weighted', 'decoder_marker_mse') - f('uniform', 'decoder_marker_mse')) - (f('weighted', 'ridge_marker_mse') - f('uniform', 'ridge_marker_mse'))),
                              'AP_change': float(np.mean([runs[(b, d, 'weighted', rep)]['target']['by_donor'][dn]['AP'] - runs[(b, d, 'uniform', rep)]['target']['by_donor'][dn]['AP'] for d in draws[b]]))}
        out['weighted_minus_uniform'][rep]['by_test_donor'] = donors
    primary = out['weighted_minus_uniform']['relu']['D_decoder_minus_ridge']
    if out['complete']:
        if primary['blocks_positive'] >= 7 and primary['mean'] > 0:
            verdict = 'replicated'
        elif primary['blocks_negative'] >= 7:
            verdict = 'contradicted'
        else:
            verdict = 'unresolved'
    else:
        verdict = 'incomplete'
    out['primary'] = {'metric': 'D = [decoder marker MSE weighted - uniform] - [ridge marker MSE weighted - uniform], ReLU model, test-donor target cells',
                      'development_value': 7.73, **primary, 'verdict': verdict}
    (S3 / 'SUMMARY.json').write_text(json.dumps(out, indent=1) + '\n')
    print('blocks', blocks, 'complete', out['complete'], '| PRIMARY D (relu):', ' '.join('%+.2f' % v for v in primary['by_block']), '| mean %+.2f CI [%+.2f, %+.2f] | %d/%d positive, one-sided p %.4f | verdict: %s' % (
        primary['mean'], *primary['t_interval_95'], primary['blocks_positive'], len(blocks), primary['sign_test_one_sided_p_positive'], verdict))
    show = ['AP', 'AP_markers_removed', 'AP_control', 'decoder_marker_mse', 'ridge_marker_mse', 'decoder_fitted_mse', 'TRDC|ridge_intact|correlation', 'TRDC|ridge_own_removed|correlation',
            'TRDC|ridge_intact|detection_auc', 'TRDC|ridge_own_removed|detection_auc', 'TRDC|original_decoder|offset2', 'TRDC|original_decoder|centered_error']
    for rep in ['pca', 'relu']:
        print('==', rep)
        for k in show:
            w = out['weighted_minus_uniform'][rep][k]
            print('  %-38s uniform %7.3f weighted %7.3f | change %+7.3f CI [%+.3f, %+.3f] | %d up %d down | blocks %s' % (
                k, out['levels'][f'{rep}|uniform'][k]['mean'], out['levels'][f'{rep}|weighted'][k]['mean'], w['mean'], *w['t_interval_95'], w['blocks_positive'], w['blocks_negative'],
                ' '.join('%+.2f' % v for v in w['by_block'])))
        dd = out['weighted_minus_uniform'][rep]['D_decoder_minus_ridge']
        print('  D: mean %+.2f CI [%+.2f, %+.2f] %d/%d positive | within-block sd over draws %s' % (dd['mean'], *dd['t_interval_95'], dd['blocks_positive'], len(blocks), out['weighted_minus_uniform'][rep]['D_sd_within_block_over_draws']))
        print('  D by test donor:', {k: round(v['D'], 2) for k, v in out['weighted_minus_uniform'][rep]['by_test_donor'].items()})


if __name__ == '__main__':
    main()
