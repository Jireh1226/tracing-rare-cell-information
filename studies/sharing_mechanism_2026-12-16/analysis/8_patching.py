"""Cross-model patching: which single change in the encoder moves identification? Also the fair control for other cell types, the hidden-ReLU networks, and the source of marker output."""
from common import *
D = load(HERE / 'results/d_patching.json'); names = [('distinct', 'distinct part of the cDC2 profile'), ('shared', 'shared part (monocyte profile)'), ('control', "another cell type's profile (mean of 3)"), ('everything_else', 'everything except the distinct part')]
def cube(rows, f): folds = sorted({r['fold'] for r in rows}); seeds = sorted({r['seed'] for r in rows}); B = {(r['fold'], r['seed']): f(r) for r in rows}; return np.array([[B[q, s] for s in seeds] for q in folds], float)
def say(lab, X, digits=3): m, lo, hi = interval(X.mean(0)); print(f'    {lab:44s} {m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}] up {int((X > 0).sum())}/{X.size}')
for co, mo in [('HCA', 'study'), ('GSE194122', 'study'), ('HCA', 'relu100'), ('HCA', 'linear100'), ('HCA', 'pca'), ('HCA', 'hidden'), ('GSE194122', 'linear_output'), ('GSE194122', 'pca')]:
    rows = [r for r in D if r['cohort'] == co and r['model'] == mo]; print(f"\n================ {co}, {mo}, {len(rows)} pairs. AP {' / '.join(f'{cube(rows, lambda r: r['ap'][a]).mean():.3f}' for a in ARMS)}")
    for key, base, src, text in [('low<-high', 'low', 'high', '0.5% network given one response of its 5% partner'), ('high<-low', 'high', 'low', '5% network given one response of its 0.5% partner'), ('low<-weighted', 'low', 'weighted', '0.5% network given one response of its weighted partner')]:
        full = cube(rows, lambda r: r['ap'][src] - r['ap'][base]); print(f'  {text}'); say('the whole partner', full)
        for k, lab in names:
            X = cube(rows, lambda r: (np.mean([r['patched'][key][f'control{i}'] for i in range(3)]) if k == 'control' else r['patched'][key][k]) - r['ap'][base]); say(lab, X); print(f'{"":50s}= {X.mean() / full.mean():.0%} of the whole')
print('\n================ other cell types against the same monocyte profile, study networks: percent change of the distinct part with rarity, then weighting')
for co in ['HCA', 'GSE194122']:
    rows = [r for r in D if r['cohort'] == co and r['model'] == 'study']; types = set.intersection(*[set(r['against_mono']['high']) for r in rows]); out = []
    for t in types: h, l, w = [cube(rows, lambda r: r['against_mono'][a][t]['distinct']) for a in ARMS]; out.append(((l.mean(1) / h.mean(1) - 1).mean() * 100, (w.mean(1) / l.mean(1) - 1).mean() * 100, int((l < h).sum()), l.size, t))
    out.sort(); print(co, '|', '; '.join(f'{t} {a:+.1f}/{b:+.1f}% (down in {n}/{N})' for a, b, n, N, t in out[:5]), '| largest rise:', f'{out[-1][4]} {out[-1][0]:+.1f}%'); o = np.array([x[0] for x in out if x[4] != 'cDC2']); print(f'   {len(o)} other types: median {np.median(o):+.1f}%, range {o.min():+.1f} to {o.max():+.1f}%')
print('\n================ the 20 markers: linear output on cDC2 cells as own signal plus interference (Prieto et al. 2026, Eq. 4), 1 = the true elevation')
for co in ['HCA', 'GSE194122']:
    rows = [r for r in D if r['cohort'] == co and r['model'] == 'study']
    for k, lab in [('own', "marker's own input"), ('shared', 'other genes, part shared with monocytes'), ('distinct', 'other genes, distinct part')]:
        h, l, w = [cube(rows, lambda r: r['marker_output'][a][k]) for a in ARMS]; print(f'  {co} {lab}: {h.mean():.3f} {l.mean():.3f} {w.mean():.3f}'); say('rarity', l - h); say('weighting', w - l)
print('\n================ hidden-ReLU networks of the sharing experiment: average cell of each type in the eight activations, and what the decoder writes'); rows = [r for r in D if r['model'] == 'hidden']
for n in ['CD14 Mono', 'Pre-cDC']:
    for k, lab in [('parallel', f'cDC2 along {n}'), ('orthogonal', f'cDC2 orthogonal to {n}'), ('comparison', f'{n} length'), ('cosine', 'cosine'), ('out_distinct', 'decoder output, distinct part'), ('out_shared', 'decoder output, shared part')]:
        h, l, w = [cube(rows, lambda r: r['hidden'][a][n][k]) for a in ARMS]; print(f'  {lab}: {h.mean():.3f} {l.mean():.3f} {w.mean():.3f}'); say('rarity', l - h); say('weighting', w - l)
