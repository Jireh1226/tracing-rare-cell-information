# Read-only: robust gating (median + k*MAD of each donor's bulk) and independent RNA sanity checks. Prints only.
import sys, numpy as np
sys.path.insert(0, '/work/rare-cell-study/claude_review_20261118/scripts')
from common import meta, OUT, xall
m = meta()
z = np.load(OUT / 'hao_adt_tcells.npz')
P = {p: i for i, p in enumerate(z['protein'])}
clr, lab, l3, don = z['clr'], m['celltype.l2'], m['celltype.l3'], m['donor']
D = np.unique(don)
def hist(v, lo=-3, hi=5, n=32):
    h, e = np.histogram(np.clip(v, lo, hi), bins=n, range=(lo, hi))
    return ' '.join('%d' % x for x in h)
for p in ['TCR-1', 'TCR-V-2', 'TCR-V-9', 'TCR-V-7.2', 'CD161', 'TCR-2']:
    print('\n', p, 'pooled histogram, 32 bins of 0.25 from -3 to 5')
    print('  ', hist(clr[:, P[p]]))
    for d in ['P1', 'P2', 'P8']:
        print('  ', d, hist(clr[don == d, P[p]]))

def gate(p, k):
    out = np.zeros(len(lab), bool); thr = []
    for d in D:
        v = clr[don == d, P[p]].astype(np.float64)
        med = np.median(v); mad = 1.4826 * np.median(np.abs(v - med))
        t = med + k * mad; thr.append(t)
        out[don == d] = v > t
    return out, thr

x = xall()
sym = m['gene_symbol']
def rna(g):
    j = np.flatnonzero(sym == g); assert len(j) == 1, g
    return np.asarray(x[:, j[0]].todense()).ravel() > 0
R = {g: rna(g) for g in ['TRDC', 'TRGV9', 'TRDV2', 'TRAV1-2', 'SLC4A10', 'LTK', 'CD4', 'CD8A']}

def report(name, g, truth_names):
    truth = np.isin(lab, truth_names)
    tp = (g & truth).sum()
    u, c = np.unique(l3[g], return_counts=True)
    top = sorted(zip(u.tolist(), c.tolist()), key=lambda t: -t[1])[:7]
    print('%s: n=%d (%.2f%%) precision %.3f recall %.3f | per-donor %% %s | top labels %s' % (
        name, g.sum(), 100 * g.mean(), tp / max(g.sum(), 1), tp / truth.sum(), [round(100 * g[don == d].mean(), 2) for d in D], top))
    print('     RNA detection in gated vs other cells: ' + ', '.join('%s %.2f/%.3f' % (k, v[g].mean(), v[~g].mean()) for k, v in R.items()))

for k in [4, 6, 8]:
    print('\n=== k = %d MADs above each donor median ===' % k)
    vd2, t1 = gate('TCR-V-2', k); vg9, t2 = gate('TCR-V-9', k); gd, t3 = gate('TCR-1', k)
    va, t4 = gate('TCR-V-7.2', k); c161, t5 = gate('CD161', k)
    print('thresholds Vd2', np.round(t1, 2), 'Va7.2', np.round(t4, 2), 'CD161', np.round(t5, 2), 'pan-gd', np.round(t3, 2), 'Vg9', np.round(t2, 2))
    report('Vd2+', vd2, ['gdT'])
    report('Vd2+ Vg9+', vd2 & vg9, ['gdT'])
    report('pan-gd+', gd, ['gdT'])
    report('pan-gd+ or Vd2+', gd | vd2, ['gdT'])
    report('Va7.2+ CD161+', va & c161, ['MAIT'])
    report('Va7.2+ CD161+ Vd2-', va & c161 & ~vd2, ['MAIT'])
# how the published gdT sub-labels split by Vd2 protein (k=6)
vd2, _ = gate('TCR-V-2', 6)
for s in ['gdT_1', 'gdT_2', 'gdT_3', 'gdT_4', 'dnT_1', 'dnT_2', 'MAIT']:
    k = l3 == s
    print(s, 'n', k.sum(), 'Vd2+ fraction %.3f' % vd2[k].mean())
