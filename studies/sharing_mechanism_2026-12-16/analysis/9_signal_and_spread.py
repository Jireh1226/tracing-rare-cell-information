"""Why does the best linear separation of cDC2 cells fall: weaker signal or wider spread? Squared Mahalanobis distance split by the order-averaged standardization of Das Gupta 1993."""
from common import *
D = load(HERE / 'results/e_signal.json')
def cube(rows, f): folds = sorted({r['fold'] for r in rows}); seeds = sorted({r['seed'] for r in rows}); B = {(r['fold'], r['seed']): f(r) for r in rows}; return np.array([[B[q, s] for s in seeds] for q in folds], float)
def say(lab, X, whole=None): m, lo, hi = interval(X.mean(0)); print(f'    {lab:34s} {m:+8.3f} [{lo:+.3f}, {hi:+.3f}] up {int((X > 0).sum())}/{X.size}' + ('' if whole is None else f'   {m / whole:+.0%} of the change'))
for co, mo in [('HCA', 'study'), ('GSE194122', 'study'), ('HCA', 'relu100'), ('HCA', 'linear100'), ('HCA', 'pca'), ('GSE194122', 'pca')]:
    rows = [r for r in D if r['cohort'] == co and r['model'] == mo]
    for k, lab in [('mono', 'cDC2 against CD14 monocytes'), ('others', 'cDC2 against all other cells')]:
        print(f"\n{co}, {mo}, {len(rows)} pairs, {lab}: squared distance {' / '.join(f'{cube(rows, lambda r: r['D2'][k][a]).mean():.2f}' for a in ARMS)}")
        for A, B, t in [('high', 'low', 'rarity'), ('low', 'weighted', 'weighting')]:
            X = cube(rows, lambda r: r['D2'][k][B] - r['D2'][k][A]); w = X.mean(); print(f'  {t}'); say('total', X)
            for p, name in [('distinct', 'distinct part of the difference'), ('shared', 'shared part of the difference'), ('spread', 'spread around the two means')]: say(name, cube(rows, lambda r: r['parts'][f'{k}|{A}->{B}'][p]), w)
