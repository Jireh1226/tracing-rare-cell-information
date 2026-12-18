"""Does the direction result depend on the average cell that profiles are measured from? Saved networks only."""
from common import *
D = load(HERE / 'results/g_center.json'); LAB = dict(test='all test cells (used so far)', train='all training-donor cells', types='every cell type counted equally', others='test cells that are not cDC2', own="each condition's own training sample")
def cube(rows, f): folds = sorted({r['fold'] for r in rows}); seeds = sorted({r['seed'] for r in rows}); B = {(r['fold'], r['seed']): f(r) for r in rows}; return np.array([[B[q, s] for s in seeds] for q in folds], float)
def row(lab, rows, f):
    T = np.array([cube(rows, lambda r: f(r['v'][a])) for a in ARMS]); t = f'   {lab:44s}' + ' '.join(f'{v:7.3f}' for v in T.mean((1, 2)))
    for n, i, j in [('rarity', 1, 0), ('weighting', 2, 1)]: c = T[i] - T[j]; m, lo, hi = interval(c.mean(0)); t += f' | {n} {m:+.3f} [{lo:+.3f}, {hi:+.3f}] = {m / T[j].mean():+.1%}, up {int((c > 0).sum())}/{c.size}'
    print(t)
for co, mo in [('HCA', 'study'), ('GSE194122', 'study'), ('HCA', 'hidden')]:
    rows = [r for r in D if r['cohort'] == co and r['model'] == mo]; keys = list(rows[0]['v']['high'])
    for t in dict.fromkeys(k.split('|')[1] for k in keys):
        print(f'\n================ {co}, {mo}, {len(rows)} pairs, cDC2 against {t}'); row('distance between the two average cells (needs no center)', rows, lambda e: e[f'gap|{t}'])
        for n in LAB:
            if f'{n}|{t}' in keys:
                print(f'-- measured from {LAB[n]}')
                for k, lab in [('shared', 'shared part'), ('leak', 'distinct expression on its direction'), ('parallel', 'everything along the comparison direction'), ('distinct', 'distinct part'), ('cosine', 'cosine')]:
                    if k in rows[0]['v']['high'][f'{n}|{t}']: row(lab, rows, lambda e: e[f'{n}|{t}'][k])
