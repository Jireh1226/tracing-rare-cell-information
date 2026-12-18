"""Recomputes headline Stage 3 numbers straight from the per-unit result files. Shares no code with scripts/s3_verdicts.py.
Reads stage3/fits/*/eval/RESULTS.json and stage3/reference/*.json only and writes nothing.
Run from the project folder: python checks/recompute_stage3.py"""
import glob
import json

import numpy as np

rec = {}
for f in sorted(glob.glob('stage3/fits/site*_draw*/eval/RESULTS.json')):
    for q in json.load(open(f)):
        rec[(q['fold'], q['draw'], q['representation'], q['condition'], q['d'])] = q
units = sorted({(k[0], k[1]) for k in rec})
ref = {k: json.load(open('stage3/reference/site%d.json' % (k + 1)))['AP'] for k in range(4)}
print('units %d, records %d, fewest unseen target cells %d' % (len(units), len(rec), min(q['unseen_target_cells'] for q in rec.values())))
for rep in ('pca', 'relu'):
    print(rep)

    def G(f, r, c, d):
        return rec[(f, r, rep, c, d)]['G'] / rec[(f, r, rep, 'N', d)]['G']

    for d in (5, 10, 50, 200):
        w = np.array([G(f, r, 'W', d) for f, r in units])
        s = np.array([G(f, r, 'S%d' % d, d) for f, r in units])
        print('  d=%-3d relative G of the 5%% share: mean %.2f, min %.2f, max %.2f, above 1.25 in %d of 12, site means %s | of the safe share: mean %.2f, max %.2f, above 1.25 in %d of 12' % (
            d, w.mean(), w.min(), w.max(), (w > 1.25).sum(), ' '.join('%.2f' % np.mean([G(f, r, 'W', d) for f, r in units if f == k]) for k in range(4)), s.mean(), s.max(), (s > 1.25).sum()))
    for d in (5, 10, 50, 200):
        gap = np.array([ref[f] - rec[(f, r, rep, 'N', d)]['AP'] for f, r in units])
        print('  d=%-3d AP at natural frequency %.3f | all-gene AP minus code AP, site means %s' % (
            d, np.mean([rec[(f, r, rep, 'N', d)]['AP'] for f, r in units]), ' '.join('%.3f' % gap[[u[0] == k for u in units]].mean() for k in range(4))))

    def P(f, r, c):
        return rec[(f, r, rep, c, 50)]['primary']

    D = np.array([(P(f, r, 'W')['decoder_marker_mse'] - P(f, r, 'N')['decoder_marker_mse']) - (P(f, r, 'W')['ridge_marker_mse'] - P(f, r, 'N')['ridge_marker_mse']) for f, r in units])
    print('  D at d=50: mean %+.2f, above 0 in %d of 12, site means %s' % (D.mean(), (D > 0).sum(), ' '.join('%.2f' % D[[u[0] == k for u in units]].mean() for k in range(4))))
