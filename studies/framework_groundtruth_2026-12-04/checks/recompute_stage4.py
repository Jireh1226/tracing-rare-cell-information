"""Recomputes headline Stage 4 numbers straight from the per-unit result files. Shares no code with scripts/s4_report.py.
Reads stage4/fits/*/eval/RESULTS.json, stage4/reference/fold*.json and stage4/spectra/fold*_pool.json only and writes nothing.
Run from the project folder: python checks/recompute_stage4.py"""
import glob
import json

import numpy as np

rec = {}
for f in sorted(glob.glob('stage4/fits/fold*_draw*/eval/RESULTS.json')):
    for q in json.load(open(f)):
        rec[(q['fold'], q['draw'], q['representation'], q['condition'], q['d'])] = q
units = sorted({(k[0], k[1]) for k in rec})
ref = {k: json.load(open('stage4/reference/fold%d.json' % k)) for k in range(4)}
pool = {k: json.load(open('stage4/spectra/fold%d_pool.json' % k)) for k in range(4)}
print('units %d, records %d' % (len(units), len(rec)))


def fm(v):
    return ' '.join('%.2f' % np.mean([x for u, x in v.items() if u[0] == k]) for k in range(4))


for rep, dims in (('pca', (5, 10, 50)), ('relu', (5, 50))):
    for d in dims:
        g = {u: rec[(u[0], u[1], rep, 'AW', d)]['G'] / rec[(u[0], u[1], rep, 'A', d)]['G'] for u in units}
        ratio = {u: rec[(u[0], u[1], rep, 'A', d)]['separation']['test']['corrected'] / rec[(u[0], u[1], rep, 'F', d)]['separation']['test']['corrected'] for u in units}
        ap = {c: np.mean([rec[(u[0], u[1], rep, c, d)]['AP'] for u in units]) for c in ('F', 'A', 'AW')}
        print('%s d=%-2d relative G of AW: fold means %s, unit min %.2f, max %.2f, above 1.25 in %d of 12 | separation on test sections, A over F: fold means %s, predicted %s | AP of F, A, AW: %.3f %.3f %.3f' % (
            rep, d, fm(g), min(g.values()), max(g.values()), sum(x > 1.25 for x in g.values()), fm(ratio),
            ' '.join('%.2f' % pool[k]['predicted_ratio'][str(d)] for k in range(4)), ap['F'], ap['A'], ap['AW']))
print('readout on all genes: mean AP over folds %.3f' % np.mean([ref[k]['AP'] for k in range(4)]))
for k in range(4):
    sp = ref[k]['spatial']
    print('  fold %d all genes: interior recall %.2f (%d of %d), border recall %.2f (%d of %d)' % (
        k, sp['interior'][0] / sp['interior'][1], sp['interior'][0], sp['interior'][1], sp['border'][0] / sp['border'][1], sp['border'][0], sp['border'][1]))
