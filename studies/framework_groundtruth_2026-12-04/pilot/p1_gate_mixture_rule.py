# Read-only feasibility check: can surface protein define gamma-delta and MAIT cells without RNA? Prints only.
import sys, numpy as np
sys.path.insert(0, '/work/rare-cell-study/claude_review_20261118/scripts')
from common import meta, OUT
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
m = meta()
print('meta keys', {k: (m[k].shape, str(m[k].dtype)) for k in m})
z = np.load(OUT / 'hao_adt_tcells.npz')
assert np.array_equal(z['cell_id'], m['cell_id']), 'order differs'
P = {p: i for i, p in enumerate(z['protein'])}
clr = z['clr']
lab, don = m['celltype.l2'], m['donor']
print('cells', len(lab), 'donors', np.unique(don).tolist())
u, c = np.unique(lab, return_counts=True)
print('labels', dict(zip(u.tolist(), c.tolist())))
for k in m:
    if 'l3' in k:
        u, c = np.unique(m[k], return_counts=True); print(k, dict(zip(u.tolist(), c.tolist())))
keys = ['TCR-1', 'TCR-2', 'TCR-V-9', 'TCR-V-2', 'TCR-V-7.2', 'CD161', 'TCR-V-24-J-18', 'CD3-1', 'CD3-2', 'CD4-1', 'CD8', 'CD56-1', 'Rat-IgG1-1', 'Rat-IgG2b']
g, ma = lab == 'gdT', lab == 'MAIT'
print('\nprotein: median all | gdT | MAIT | rest ; AUC(gdT vs rest) AUC(MAIT vs rest)')
for p in keys:
    v = clr[:, P[p]]
    print('%-14s %.2f | %.2f | %.2f | %.2f ; %.3f %.3f' % (p, np.median(v), np.median(v[g]), np.median(v[ma]), np.median(v[~g & ~ma]), roc_auc_score(g, v), roc_auc_score(ma, v)))

def thr(v):
    """Two-component Gaussian mixture; threshold where the upper component's posterior passes 0.5. Returns threshold and Ashman's D."""
    gm = GaussianMixture(2, random_state=0, n_init=3).fit(v[:, None])
    mu, sd, w = gm.means_.ravel(), np.sqrt(gm.covariances_.ravel()), gm.weights_
    lo, hi = np.argsort(mu)
    grid = np.linspace(mu[lo], mu[hi], 2001)
    post = gm.predict_proba(grid[:, None])[:, hi]
    t = grid[np.argmax(post >= .5)]
    D = np.sqrt(2) * abs(mu[hi] - mu[lo]) / np.sqrt(sd[hi] ** 2 + sd[lo] ** 2)
    return float(t), float(D), float(w[hi])

print('\nper-donor mixture thresholds (threshold, Ashman D, upper weight)')
pos = {}
for p in ['TCR-1', 'TCR-2', 'TCR-V-9', 'TCR-V-2', 'TCR-V-7.2', 'CD161']:
    pos[p] = np.zeros(len(lab), bool); row = []
    for d in np.unique(don):
        k = don == d
        t, D, w = thr(clr[k, P[p]].astype(np.float64))
        pos[p][k] = clr[k, P[p]] > t
        row.append('%s %.2f/%.1f/%.3f' % (d, t, D, w))
    print('%-10s' % p, ' '.join(row))

def report(name, gate, truth):
    tp = int((gate & truth).sum())
    print('\n%s: gated %d (%.2f%% of T cells) | published label %d | overlap %d | precision %.3f recall %.3f' % (
        name, gate.sum(), 100 * gate.mean(), truth.sum(), tp, tp / max(gate.sum(), 1), tp / truth.sum()))
    u, c = np.unique(lab[gate & ~truth], return_counts=True)
    print('  gated but labelled otherwise:', dict(sorted(zip(u.tolist(), c.tolist()), key=lambda x: -x[1])[:8]))
    u, c = np.unique(don[gate], return_counts=True)
    print('  gated per donor:', dict(zip(u.tolist(), c.tolist())), '| share per donor %:', [round(100 * gate[don == d].mean(), 2) for d in np.unique(don)])

# which of TCR-1 / TCR-2 is gamma-delta: the one enriched in gdT-labelled cells
for a, b in [('TCR-1', 'TCR-2'), ('TCR-2', 'TCR-1')]:
    report('gd gate A: %s+ and %s-' % (a, b), pos[a] & ~pos[b], g)
for a in ['TCR-1', 'TCR-2']:
    report('Vd2 gate: TCR-V-2+ and %s+' % a, pos['TCR-V-2'] & pos[a], g)
report('Vg9+Vd2+ gate', pos['TCR-V-9'] & pos['TCR-V-2'], g)
report('Vd2+ alone', pos['TCR-V-2'], g)
report('MAIT gate: Va7.2+ and CD161+', pos['TCR-V-7.2'] & pos['CD161'], ma)
report('MAIT gate: Va7.2+ and CD161+ and not Vd2+', pos['TCR-V-7.2'] & pos['CD161'] & ~pos['TCR-V-2'], ma)
# RNA of the three marker genes is NOT used anywhere above.
