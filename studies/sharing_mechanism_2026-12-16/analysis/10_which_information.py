"""Where does the classification change sit in gene space? Patching of subspaces, the cell types that outrank cDC2 cells, and whether pairs that lose more distinct length lose more AP.
"V from 5%, rest from 0.5%" and "everything but V from 0.5% into 5%" are the same network up to a rotation, so each split gives two numbers: V restored alone, and V lost alone. Their mean is V's share (two-factor standardization, Das Gupta 1993)."""
from common import *
D = load(HERE / 'results/f_which.json'); S = {(r['cohort'], r['fold']): r for r in D if r['model'] == 'setup'}; N = {'between': "all differences between types' means", 'others': 'of which: among the other types', 'only': 'of which: the one direction only cDC2 has', 'nearest1': 'cDC2 minus its nearest type', 'nearest2': 'cDC2 minus its 2 nearest types', 'nearest4': 'cDC2 minus its 4 nearest types', 'nearest8': 'cDC2 minus its 8 nearest types', 'control8': '8 differences among the farthest types', 'cdc2_within8': '8 main directions among cDC2 cells', 'between_and_within8': 'between types plus those 8'}
def cube(rows, f): folds = sorted({r['fold'] for r in rows}); seeds = sorted({r['seed'] for r in rows}); B = {(r['fold'], r['seed']): f(r) for r in rows}; return np.array([[B[q, s] for s in seeds] for q in folds], float)
def ci(X, d=3): m, lo, hi = interval(X.mean(0)); return f'{m:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]'
for (co, f), s in S.items(): print(co, 'fold', f, '| nearest types', ', '.join(s['order'][:8]), '| dimensions', s['dims'], f"| part of (cDC2 - nearest type) that other types cannot reproduce {s['only_share']:.2f} | AP of a score read straight from the genes:", ', '.join(f'{k} {v:.3f}' for k, v in s['raw_ap'].items()))
for co, mo in [('HCA', 'study'), ('GSE194122', 'study'), ('HCA', 'linear100'), ('HCA', 'pca'), ('GSE194122', 'pca')]:
    rows = [r for r in D if r['cohort'] == co and r['model'] == mo]; H, L, W = [cube(rows, lambda r: r['ap'][a]) for a in ARMS]; drop = H - L; print(f'\n================ {co}, {mo}, {len(rows)} pairs: AP {H.mean():.3f} / {L.mean():.3f} / {W.mean():.3f}; change to explain {ci(drop)}')
    print(f"{'':44s}{'restored alone':>28s}{'lost alone':>36s}{'share of the change':>24s}")
    for k, lab in N.items():
        a = cube(rows, lambda r: r['patched']['low<-high'][k]) - L; b = H - cube(rows, lambda r: r['patched']['high<-low'][k]); print(f'{lab:44s}{ci(a):>28s} {a.mean() / drop.mean():4.0%}   {ci(b):>28s} {b.mean() / drop.mean():4.0%}{(a + b).mean() / 2 / drop.mean():12.0%}')
    chk = np.abs(cube(rows, lambda r: r['patched']['low<-high']['between']) - cube(rows, lambda r: r['patched']['high<-low']['all_but_between'])); print(f'same network from either side: mean absolute difference {chk.mean():.4f}')
print('\n================ which cells outrank the median cDC2 cell of their donor? cells per cDC2 cell, 5% / 0.5% / weighted')
for co in ['HCA', 'GSE194122']:
    rows = [r for r in D if r['cohort'] == co and r['model'] == 'study']; types = sorted({t for r in rows for t in r['mistakes']['high']['above_median']} - {'cDC2'}); A = {t: np.array([cube(rows, lambda r: r['mistakes'][a]['above_median'].get(t, 0)) for a in ARMS]) for t in types}; T = sum(A.values()); print(f"{co}: all types {' / '.join(f'{v:.3f}' for v in T.mean((1, 2)))}; rarity {ci(T[1] - T[0])} up {int((T[1] > T[0]).sum())}/{T[0].size}")
    for t in sorted(types, key=lambda t: -(A[t][1] - A[t][0]).mean())[:7]: print(f"   {t:24s}{' / '.join(f'{v:.3f}' for v in A[t].mean((1, 2)))}; rarity {ci(A[t][1] - A[t][0])} = {(A[t][1] - A[t][0]).mean() / (T[1] - T[0]).mean():.0%} of the rise")
print('\n================ do pairs that lose more distinct length also lose more AP? Correlation over pairs after removing each fold\'s mean')
C = {(r['cohort'], r['fold'], r['seed'], r['arm']): r for r in load(HERE / 'results/c_directions.json') if r['model'] == 'study'}
for co, mono in [('HCA', 'CD14 Mono'), ('GSE194122', None)]:
    K = sorted({k[1:3] for k in C if k[0] == co}); folds = np.array([k[0] for k in K]); r0 = C[co, *K[0], 'high']; mono = mono or [k for k in r0['test'] if k.startswith('CD14')][0]
    get = lambda fn: np.array([fn(C[co, f, s, 'low']) - fn(C[co, f, s, 'high']) for f, s in K]); center = lambda v: v - np.array([v[folds == f].mean() for f in folds]); apd = center(get(lambda r: np.mean(r['ap']['all'])))
    for k in ['distinct', 'shared', 'leak', 'cosine']:
        x = center(get(lambda r: r['test'][mono][k])); r, _ = stats.pearsonr(x, apd); n = len(K) - len(set(folds)) - 1; t = r * sqrt(n / (1 - r * r)); z = np.arctanh(r); h = 1.96 / sqrt(n - 1); print(f'{co} change in {k:9s} with change in AP: r = {r:+.2f} [{np.tanh(z - h):+.2f}, {np.tanh(z + h):+.2f}], p = {2 * stats.t.sf(abs(t), n):.3g}')
    x = center(get(lambda r: r['axis']['signal'] / r['axis']['sd_mono'])); r, p = stats.pearsonr(x, apd); print(f'{co} change in gap/spread on the distinct axis with change in AP: r = {r:+.2f}')
print('\n================ how strongly the encoder responds to each set of directions: |W V|^2, 5% / 0.5% / weighted')
for co, mo in [('HCA', 'study'), ('GSE194122', 'study'), ('HCA', 'linear100'), ('HCA', 'pca'), ('GSE194122', 'pca')]:
    rows = [r for r in D if r['cohort'] == co and r['model'] == mo]; print(f'{co}, {mo}')
    for k in ['between', 'others', 'only', 'nearest8', 'control8', 'cdc2_within8']:
        H, L, W = [cube(rows, lambda r: r['change'][k][a]) for a in ARMS]; print(f'   {N[k]:44s}{H.mean():8.3f} / {L.mean():.3f} / {W.mean():.3f}; rarity {ci(L - H)} = {(L - H).mean() / H.mean():+.1%}, up {int((L > H).sum())}/{H.size}; weighting {ci(W - L)} = {(W - L).mean() / L.mean():+.1%}')
