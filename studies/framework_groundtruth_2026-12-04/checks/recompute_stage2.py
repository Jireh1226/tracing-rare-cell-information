"""Recomputes headline Stage 2 numbers straight from the per-unit result files. Shares no code with scripts/verdicts.py.
Reads stage2/fits/*/eval/RESULTS.json only and writes nothing. Run from the project folder: python checks/recompute_stage2.py"""
import glob
import json

import numpy as np

for target in ('Vd2', 'MAIT'):
    files = sorted(glob.glob('stage2/fits/%s_fold*_draw*/eval/RESULTS.json' % target))
    rec = {}
    for f in files:
        for q in json.load(open(f)):
            rec[(q['fold'], q['draw'], q['representation'], q['condition'], q['d'])] = q
    units = sorted({(k[0], k[1]) for k in rec})
    folds = np.array([u[0] for u in units])
    print('%s: %d result files, %d units' % (target, len(files), len(units)))

    def val(rep, cond, d, key):
        return np.array([rec[(f, r, rep, cond, d)][key] for f, r in units])

    def fm(x):
        return ' '.join('%.3f' % x[folds == k].mean() for k in range(4))

    for rep in ('pca', 'relu'):
        dap = val(rep, 'AW', 50, 'AP') - val(rep, 'A', 50, 'AP')
        print('  %s AP change AW minus A at d=50: mean %+.3f, above 0 in %d of 12, fold means %s' % (rep, dap.mean(), (dap > 0).sum(), fm(dap)))
        ga = val(rep, 'A', 50, 'G')
        print('  %s relative G by cells at a 5%% share: %s' % (rep, ' '.join('%s %.2f' % (c, (val(rep, c, 50, 'G') / ga).mean()) for c in ('N50W', 'AW', 'N280W', 'N500W'))))
        print('  %s relative G by loss share: %s' % (rep, ' '.join('%s %.2f' % (c, (val(rep, c, 50, 'G') / ga).mean()) for c in ('W1', 'W2', 'AW', 'W10', 'W20'))))
        print('  %s relative G of AW by d: %s' % (rep, ' '.join('d%d %.2f' % (d, (val(rep, 'AW', d, 'G') / val(rep, 'A', d, 'G')).mean()) for d in (5, 10, 50))))
        print('  %s AP at natural frequency by d: %s' % (rep, ' '.join('d%d %.3f' % (d, val(rep, 'A', d, 'AP').mean()) for d in (5, 10, 25, 50, 100, 200))))
        dec = {c: np.array([rec[(f, r, rep, c, 50)]['primary']['decoder_marker_mse'] for f, r in units]) for c in ('A', 'AW', 'N500W')}
        rdg = {c: np.array([rec[(f, r, rep, c, 50)]['primary']['ridge_marker_mse'] for f, r in units]) for c in ('A', 'AW', 'N500W')}
        print('  %s decoder error A, AW, N500W: %.2f %.2f %.2f | readout error: %.2f %.2f %.2f' % tuple([rep] + [dec[c].mean() for c in dec] + [rdg[c].mean() for c in rdg]))
        D = (rdg['A'] - rdg['AW']) - (dec['A'] - dec['AW'])
        print('  %s D: mean %+.2f, above 0 in %d of 12, fold means %s' % (rep, D.mean(), (D > 0).sum(), fm(D)))
    print('  index of AW (pca records) by d: %s' % ' '.join('d%d %.2f' % (d, val('pca', 'AW', d, 'index').mean()) for d in (5, 10, 50, 200)))
