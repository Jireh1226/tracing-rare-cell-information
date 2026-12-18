# Read-only: valley thresholds from protein distributions alone. Prints only.
import sys, numpy as np
sys.path.insert(0, '/work/rare-cell-study/claude_review_20261118/scripts')
from common import meta, OUT, xall
from scipy.stats import gaussian_kde
m = meta(); z = np.load(OUT / 'hao_adt_tcells.npz')
P = {p: i for i, p in enumerate(z['protein'])}
clr, lab, l3, don = z['clr'], m['celltype.l2'], m['celltype.l3'], m['donor']; D = np.unique(don)
x = xall(); sym = m['gene_symbol']
def rna(g):
    j = np.flatnonzero(sym == g); return np.asarray(x[:, j[0]].todense()).ravel() > 0
R = {g: rna(g) for g in ['TRDC', 'TRGV9', 'TRDV2', 'TRAV1-2', 'SLC4A10', 'KLRB1']}
def valley(v, lo, hi, bw=.15):
    grid = np.linspace(lo, hi, 201); dens = gaussian_kde(v, bw_method=bw / v.std())(grid)
    return float(grid[np.argmin(dens)])
def gate(p, lo, hi, mask=None):
    out = np.zeros(len(lab), bool); thr = []
    for d in D:
        k = (don == d) if mask is None else (don == d) & mask
        t = valley(clr[k, P[p]].astype(np.float64), lo, hi); thr.append(t)
        out[don == d] = clr[don == d, P[p]] > t
    return out, np.round(thr, 2)
def report(name, g, truth_names):
    truth = np.isin(lab, truth_names); tp = (g & truth).sum()
    u, c = np.unique(l3[g], return_counts=True); top = sorted(zip(u.tolist(), c.tolist()), key=lambda t: -t[1])[:8]
    print('%s: n=%d (%.2f%%) precision %.3f recall %.3f\n   per-donor n %s\n   per-donor %% %s\n   labels %s' % (name, g.sum(), 100 * g.mean(), tp / g.sum(), tp / truth.sum(),
          [int(g[don == d].sum()) for d in D], [round(100 * g[don == d].mean(), 2) for d in D], top))
    print('   RNA detection gated/other: ' + ', '.join('%s %.2f/%.3f' % (k, v[g].mean(), v[~g].mean()) for k, v in R.items()))
vd2, t = gate('TCR-V-2', 0.5, 2.75); print('Vd2 valley thresholds', t); report('Vd2+', vd2, ['gdT'])
va, t = gate('TCR-V-7.2', -0.75, 1.25); print('\nVa7.2 valley thresholds', t); report('Va7.2+', va, ['MAIT'])
print('\nCD161 histogram among Va7.2+ cells (32 bins of 0.25 from -3 to 5):', ' '.join(str(c) for c in np.histogram(np.clip(clr[va, P['CD161']], -3, 5), bins=32, range=(-3, 5))[0]))
c161, t = gate('CD161', -0.5, 1.5, mask=va); print('CD161 valley thresholds within Va7.2+ cells', t)
report('Va7.2+ CD161hi', va & c161, ['MAIT']); report('Va7.2+ CD161hi Vd2-', va & c161 & ~vd2, ['MAIT'])
mt = va & c161 & ~vd2
print('\nCD8/CD4 protein in gated MAIT: CD8 median %.2f (others %.2f), CD4-1 median %.2f (others %.2f)' % (np.median(clr[mt, P['CD8']]), np.median(clr[~mt, P['CD8']]), np.median(clr[mt, P['CD4-1']]), np.median(clr[~mt, P['CD4-1']])))
print('published MAIT not gated: n', int(((lab == 'MAIT') & ~mt).sum()), '| of those Va7.2+', int(((lab == 'MAIT') & ~mt & va).sum()))
print('published gdT not Vd2+: by l3', dict(zip(*[a.tolist() for a in np.unique(l3[(lab == 'gdT') & ~vd2], return_counts=True)])))
# sensitivity of the Vd2 gate to the threshold: counts at fixed thresholds
for th in [1.0, 1.5, 2.0, 2.5]:
    g = clr[:, P['TCR-V-2']] > th; print('Vd2 >', th, 'n', int(g.sum()), 'TRDC detection %.3f' % R['TRDC'][g].mean(), 'published gdT share %.3f' % (lab[g] == 'gdT').mean())
