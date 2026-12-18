"""Three challenges to the direction result: other cell types as controls, the gene-program directions of the report, and signal against noise on the distinct axis."""
from importlib import import_module
from common import *
m6 = import_module('6_directions'); D, SET, grab, row = m6.D, m6.SET, m6.grab, m6.row
for co in ['HCA', 'GSE194122']:
    R = {(r['fold'], r['seed'], r['arm']): r for r in D if r['cohort'] == co and r['model'] == 'study'}; folds = sorted({k[0] for k in R}); seeds = sorted({k[1] for k in R}); T = {}
    for f in folds:
        for t in SET[co, f]['types']:
            for k in ['distinct', 'shared', 'length']: T.setdefault((t, k), []).append(np.mean([[R[f, s, a]['types'][t][k] for a in ARMS] for s in seeds], 0))
    print(f'\n================ {co}: percent change of each cell type\'s own distinct part (against its nearest type), study networks; types present in every fold'); rows = []
    for t in {k[0] for k in T}:
        if len(T[t, 'distinct']) == len(folds): v = np.array(T[t, 'distinct']); s = np.array(T[t, 'shared']); L = np.array(T[t, 'length']); rows.append((float(np.mean(v[:, 1] / v[:, 0] - 1) * 100), float(np.mean(v[:, 2] / v[:, 1] - 1) * 100), float(np.mean(s[:, 1] / s[:, 0] - 1) * 100), float(np.mean(L[:, 1] / L[:, 0] - 1) * 100), t))
    rows.sort(); print(f"{'cell type':24s}{'distinct, rarity':>18s}{'distinct, weighting':>21s}{'shared, rarity':>16s}{'whole length, rarity':>22s}")
    for a, b, c, d, t in rows[:6] + rows[-3:]: print(f'{t:24s}{a:+17.1f}%{b:+20.1f}%{c:+15.1f}%{d:+21.1f}%')
    o = np.array([r[0] for r in rows if r[4] != 'cDC2']); print(f'{len(o)} other types: median {np.median(o):+.1f}%, range {o.min():+.1f}% to {o.max():+.1f}%')
print('\n================ signal and spread along the distinct axis, study networks')
for co in ['HCA', 'GSE194122']:
    for k, lab in [('signal', 'cDC2 minus monocyte mean'), ('sd_cdc2', 'spread of cDC2 cells'), ('sd_mono', 'spread of monocytes')]: row(f'{co}: {lab}', grab(co, 'study', lambda r: r['axis'][k]))
    row(f'{co}: gap divided by monocyte spread', grab(co, 'study', lambda r: r['axis']['signal'] / r['axis']['sd_mono']))
print('\n================ gene-program directions (report Table 2), study networks')
for co in ['HCA', 'GSE194122']:
    # the closest program is chosen once per fold, as the report does: highest mean cosine in latent space among the 5% networks
    angle = lambda G, c: G[c] / np.sqrt(np.diag(G) * G[c, c])
    CLOSE = {}
    for f in sorted({r['fold'] for r in D if r['cohort'] == co and r['model'] == 'study'}): c = SET[co, f]['dendritic']; m = np.mean([angle(np.array(r['programs']), c) for r in D if r['cohort'] == co and r['model'] == 'study' and r['fold'] == f and r['arm'] == 'high'], 0); m[c] = -9; CLOSE[f] = int(m.argmax())
    print(f'{co}: closest program by fold {CLOSE}')
    def prog(r, what):
        s = SET[r['cohort'], r['fold']]; G = np.array(r['programs']); g = np.array(s['gene_gram']); c = s['dendritic']; cos = angle(G, c); o = [k for k in range(len(G)) if k != c]; k = CLOSE[r['fold']]
        if what == 'rms': return np.sqrt(np.mean(cos[o] ** 2))
        if what == 'length': return np.sqrt(G[c, c])
        if what == 'others': return np.mean(np.sqrt(np.diag(G))[o])
        if what == 'inner': return np.sqrt(np.mean((G[c, o] / np.sqrt(np.diag(G)[o])) ** 2))
        al = g[c, k] / g[k, k]; Lk = np.sqrt(G[k, k]); leak = (G[c, k] - al * G[k, k]) / Lk; return dict(shared=al * Lk, leak=leak, distinct=np.sqrt(max(G[c, c] - 2 * al * G[c, k] + al * al * G[k, k] - leak ** 2, 0)), cosine=cos[k])[what]
    for w, lab in [('rms', 'rms cosine with the other 19 (Table 2)'), ('inner', 'rms projection on the other 19 directions'), ('length', 'length of the cDC2 program direction'), ('others', 'mean length of the other 19'), ('cosine', 'cosine with the closest program'), ('shared', 'shared part with the closest program'), ('leak', 'distinct expression on its direction'), ('distinct', 'distinct part')]: row(f'{co}: {lab}', grab(co, 'study', lambda r: prog(r, w)))
print('\n================ how much of the change in cosine with monocytes comes from each part? (average over the orders of changing them, Das Gupta 1993)')
from itertools import permutations
for co in ['HCA', 'GSE194122']:
    mo = m6.MONO[co]; V = {k: grab(co, 'study', lambda r: r['test'][mo][k]) for k in ['shared', 'leak', 'distinct']}; cosine = lambda s, l, d: (s + l) / np.sqrt((s + l) ** 2 + d ** 2)
    for lab, i, j in [('rarity', 1, 0), ('weighting', 2, 1)]:
        part = dict.fromkeys(V, 0)
        for order in permutations(V):
            now = {k: V[k][..., j] for k in V}
            for k in order: b = cosine(*[now[q] for q in ['shared', 'leak', 'distinct']]); now[k] = V[k][..., i]; part[k] = part[k] + (cosine(*[now[q] for q in ['shared', 'leak', 'distinct']]) - b) / 6
        print(f'{co} {lab}: total {sum(part.values()).mean():+.4f} =', ', '.join(f'{k} {v.mean():+.4f} [{interval(v.mean(0))[1]:+.4f}, {interval(v.mean(0))[2]:+.4f}]' for k, v in part.items()))
