"""Step 2, further tabulation of saved results (no fitting).

1. Contrasts on outcomes already defined in the protocol that the first summary did not print
   (control population, identification with markers removed, decoder error).
2. One contrast that is NOT in the protocol's list, added while reading the results and labelled post hoc:
   E - CW, 500 unweighted against 50 weighted target cells, both in a 10,000-cell sample at a 5% loss share.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path('/work/rare-cell-study/robustness_extension_2026-11-19/step2_rarity')
PRIMARY = {'gdT': 'TRDC', 'MAIT': 'SLC4A10'}


def main(target):
    marker = PRIMARY[target]
    runs = {}
    for p in sorted((HERE / 'output' / target).glob('fold*_draw*/RESULTS.json')):
        f, d = [int(v) for v in p.parent.name.replace('fold', '').split('_draw')]
        for r in json.loads(p.read_text()):
            runs[(f, d, r['condition'], r['representation'])] = r

    def get(f, d, cond, rep):
        return runs.get((f, d, cond, rep)) or runs[(f, d, cond, 'relu_matched_presentations')]
    val = {'AP': lambda r: r['target']['AP'], 'AP_markers_removed': lambda r: r['target_markers_removed']['AP'], 'AP_control': lambda r: r['control_population']['AP'],
           'decoder_mse3': lambda r: float(np.mean([m['original_decoder']['mse'] for m in r['markers'].values()])),
           'ridge_mse3': lambda r: float(np.mean([m['ridge_intact']['mse'] for m in r['markers'].values()])),
           'ridge_corr': lambda r: r['markers'][marker]['ridge_intact']['correlation'], 'ridge_corr_own_removed': lambda r: r['markers'][marker]['ridge_own_removed']['correlation'],
           'ridge_auc': lambda r: r['markers'][marker]['ridge_intact']['detection_auc'], 'ridge_auc_own_removed': lambda r: r['markers'][marker]['ridge_own_removed']['detection_auc'],
           'cell_mse_other': lambda r: r['whole_cell_mse']['test_other_sample'], 'reference': lambda r: float(np.mean([m['ridge_intact']['reference_mse_target_mean'] for m in r['markers'].values()]))}
    out = {'target': target, 'post_hoc_note': 'E-CW was not in the protocol list of contrasts; it compares pre-specified conditions on pre-specified outcomes', 'contrasts': {}}
    pairs = [('AW', 'A', 'listed'), ('CW', 'C', 'listed'), ('E', 'C', 'listed'), ('B', 'A', 'listed'), ('B', 'AW', 'listed'), ('E', 'B', 'listed'), ('A', 'C', 'listed'), ('E', 'CW', 'post hoc')]
    for rep in ['pca', 'relu_matched_presentations', 'relu_400_epochs']:
        print('==', target, rep)
        for a, b, status in pairs:
            ent = {'status': status}
            line = []
            for k, fn in val.items():
                if k == 'reference':
                    continue
                v = [fn(get(f, d, a, rep)) - fn(get(f, d, b, rep)) for f in range(4) for d in range(3)]
                bf = [float(np.mean(v[3 * f:3 * f + 3])) for f in range(4)]
                ent[k] = {'mean': float(np.mean(bf)), 'by_fold': bf, 'up': int(sum(x > 0 for x in v)), 'n': len(v)}
                if k in ('AP', 'AP_markers_removed', 'AP_control', 'decoder_mse3', 'ridge_mse3', 'ridge_corr_own_removed'):
                    line.append('%s %+.3f (%d/12)' % (k, ent[k]['mean'], ent[k]['up']))
            out['contrasts'][f'{rep}|{a}-{b}'] = ent
            print('  %-6s %-9s' % (a + '-' + b, status), ' | '.join(line))
        lv = {c: {k: float(np.mean([fn(get(f, d, c, rep)) for f in range(4) for d in range(3)])) for k, fn in val.items()} for c in ['A', 'AW', 'B', 'C', 'CW', 'E']}
        out.setdefault('levels', {})[rep] = lv
        print('  levels ridge_mse3:', {c: round(v['ridge_mse3'], 2) for c, v in lv.items()}, 'reference', round(lv['A']['reference'], 2), '| ridge_auc', {c: round(v['ridge_auc'], 3) for c, v in lv.items()}, '| auc own removed', {c: round(v['ridge_auc_own_removed'], 3) for c, v in lv.items()})
    # per-donor AP changes, mean over draws, for the two weighting contrasts and the joint contrast
    for rep in ['pca', 'relu_matched_presentations']:
        for a, b in [('AW', 'A'), ('E', 'C'), ('B', 'A')]:
            donors = {}
            for f in range(4):
                for dn in get(f, 0, a, rep)['target']['by_donor']:
                    donors[dn] = round(float(np.mean([get(f, d, a, rep)['target']['by_donor'][dn]['AP'] - get(f, d, b, rep)['target']['by_donor'][dn]['AP'] for d in range(3)])), 3)
            out.setdefault('donor_AP', {})[f'{rep}|{a}-{b}'] = donors
            print('  donors', rep, a + '-' + b, donors)
    # spread over draws within fold, for AP in each condition
    sd = {c: float(np.mean([np.std([get(f, d, c, 'pca')['target']['AP'] for d in range(3)], ddof=1) for f in range(4)])) for c in ['A', 'AW', 'B', 'C', 'CW', 'E']}
    sdr = {c: float(np.mean([np.std([get(f, d, c, 'relu_matched_presentations')['target']['AP'] for d in range(3)], ddof=1) for f in range(4)])) for c in ['A', 'AW', 'B', 'C', 'CW', 'E']}
    out['AP_sd_over_draws_within_fold'] = {'pca': sd, 'relu': sdr}
    print('  AP sd over draws within fold: pca', {k: round(v, 3) for k, v in sd.items()}, 'relu', {k: round(v, 3) for k, v in sdr.items()})
    b = [r['boundary'] for r in runs.values() for m in r['markers'].values() for r in [m['ridge_intact'], m['ridge_own_removed']]]
    print('  ridge selections at grid edge:', sum(b), 'of', len(b), '| logistic at edge:', sum(r['target']['selection']['boundary'] for r in runs.values()), 'of', len(runs))
    (HERE / f'SUMMARY_EXTRA_{target}.json').write_text(json.dumps(out, indent=1) + '\n')


if __name__ == '__main__':
    main(sys.argv[1])
