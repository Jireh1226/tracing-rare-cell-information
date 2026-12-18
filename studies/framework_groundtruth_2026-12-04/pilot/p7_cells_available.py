# Read-only: how many protein-defined target cells does each fold have for fitting, validation and test? Prints only.
import sys, numpy as np
sys.path.insert(0, '/work/rare-cell-study/claude_review_20261118/scripts')
from common import meta, OUT, DATA, RAR, _cache
from scipy.stats import gaussian_kde
m = meta(); z = np.load(OUT / 'hao_adt_tcells.npz'); P = {p: i for i, p in enumerate(z['protein'])}
clr, lab, don = z['clr'], m['celltype.l2'], m['donor']; D = np.unique(don)
def valley(v, lo, hi, bw=.15):
    grid = np.linspace(lo, hi, 201); return float(grid[np.argmin(gaussian_kde(v, bw_method=bw / v.std())(grid))])
def gate(p, lo, hi, mask=None):
    out = np.zeros(len(lab), bool)
    for d in D:
        k = (don == d) if mask is None else (don == d) & mask
        out[don == d] = clr[don == d, P[p]] > valley(clr[k, P[p]].astype(np.float64), lo, hi)
    return out
vd2 = gate('TCR-V-2', 0.5, 2.75); va = gate('TCR-V-7.2', -0.75, 1.25); mait = va & gate('CD161', -0.5, 1.5, mask=va)
print('overlap Vd2+ and MAIT gate:', int((vd2 & mait).sum()))
for f in range(4):
    sp = np.load(RAR / f'fold{f}/split.npz'); rs = np.load(DATA / f'readouts_fold{f}/split_seed0.npz')
    ix = {k.replace('_cells', ''): np.array([_cache['ci'][c] for c in sp[k]]) for k in ['training_cells', 'validation_cells', 'test_cells']}
    rep = np.array([_cache['ci'][c] for c in rs['representation_cells']])
    print('fold', f, 'donors train', np.unique(don[ix['training']]).tolist(), 'val', np.unique(don[ix['validation']]).tolist(), 'test', np.unique(don[ix['test']]).tolist(), '| keys in readout split', [k for k in rs.files])
    for name, g, pub in [('Vd2+', vd2, 'gdT'), ('MAIT gate', mait, 'MAIT')]:
        print('   %-9s representation pool %d of %d (by donor %s) | published-label pool %d | training %d | validation %d of %d | test %d of %d (%.2f%%; by donor %s)' % (
            name, g[rep].sum(), len(rep), {d: int((g[rep] & (don[rep] == d)).sum()) for d in np.unique(don[rep])}, (lab[rep] == pub).sum(), g[ix['training']].sum(),
            g[ix['validation']].sum(), len(ix['validation']), g[ix['test']].sum(), len(ix['test']), 100 * g[ix['test']].mean(), {d: int((g[ix['test']] & (don[ix['test']] == d)).sum()) for d in np.unique(don[ix['test']])}))
