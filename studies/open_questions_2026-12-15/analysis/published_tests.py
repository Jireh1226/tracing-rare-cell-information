"""Published statistics for the settled questions. Wilcoxon signed-ranks test over donors (Demsar, JMLR 2006), paired t-intervals over seeds,
two one-sided tests for a claimed absence (Lakens, 2017), memorization values (Feldman & Zhang, NeurIPS 2020), two-factor decomposition (Das Gupta, 1993, Eqs. 2.7 and 2.8)."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1]; sup = here.parent / 'superposition_test_2026-12-15' / 'results'; load = lambda p: json.loads(p.read_text()); arms = ['high', 'low', 'weighted']
def ci(v, c=.95): v = np.asarray(v, float); h = stats.t.ppf((1 + c) / 2, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return v.mean(), v.mean() - h, v.mean() + h
def donors(d, what):
    d = np.asarray(d, float); p = stats.wilcoxon(d, zero_method='zsplit', method='exact' if not (d == 0).any() and len(set(np.abs(d))) == len(d) else 'auto').pvalue
    r = stats.rankdata(np.abs(d)); z = r[d == 0].sum() / 2; T = min(r[d > 0].sum() + z, r[d < 0].sum() + z); print(f'   {what}: mean {d.mean():+.3f}, {int((d < 0).sum())} down and {int((d > 0).sum())} up of {len(d)} donors | signed-ranks T = {T:g}, p = {p:.3f}')
    return p
def absent(v, bound, what): t = ci(v, .90); ok = abs(t[1]) < bound and abs(t[2]) < bound; print(f'   {what}: 90% interval [{t[1]:+.4f}, {t[2]:+.4f}] against bounds of +/-{bound:.4f} | equivalent to no effect: {"YES" if ok else "NO"}'); return ok

print('===== 2. Does nonlinear superposition cause the loss? AP against all marrow cells, same network with and without the ReLU output (5 seeds, 8 donors)')
m = load(sup / 'marrow.json'); pick = dict(relu=lambda r: r['model'] == 'original' and r['checkpoint'] == 'checkpoint_0100.npz', linear=lambda r: r['model'] == 'linear_output', pca=lambda r: r['model'] == 'pca'); D = {}
for k, q in pick.items():
    R = {(r['fold'], r['seed'], r['arm']): r['ap_activations'] for r in m if q(r)}; seeds = sorted({x[1] for x in R}); D[k] = np.array([[np.concatenate([R[f, s, a] for f in range(3)]) for a in arms] for s in seeds])
    fall = D[k][:, 1] - D[k][:, 0]; c = ci(fall.mean(1)); print(f'  {k}: AP {np.round(D[k].mean((0, 2)), 3).tolist()} | fall with rarity {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] over seeds'); donors(fall.mean(0), 'fall with rarity')
g = (D['relu'][:, 1] - D['relu'][:, 0]) - (D['linear'][:, 1] - D['linear'][:, 0]); c = ci(g.mean(1)); print(f'  the ReLU network loses less by {c[0]:+.3f} [{c[1]:+.3f}, {c[2]:+.3f}] over seeds'); donors(g.mean(0), 'ReLU fall minus linear fall')

print('\n===== 4. Neuron sharing, 200 new seeds')
d = load(here / 'results' / 'sharing.json'); V = {(r['fold'], r['seed'], r['arm']): r['sharing'] for r in d}; S = sorted({r['seed'] for r in d}); X = np.array([[np.mean([np.mean(V[f, s, a]) for f in range(3)]) for a in arms] for s in S]); Y = np.array([[np.concatenate([V[f, s, a] for f in range(3)]) for a in arms] for s in S])
for n, i, j in [('rarity', 1, 0), ('weighting', 2, 1), ('weighted against 5%', 2, 0)]: c = ci(X[:, i] - X[:, j]); print(f'  {n}: {c[0]:+.4f} [{c[1]:+.4f}, {c[2]:+.4f}] | paired t-test p = {stats.ttest_rel(X[:, i], X[:, j]).pvalue:.2g}'); donors((Y[:, i] - Y[:, j]).mean(0), n)
rise = (X[:, 1] - X[:, 0]).mean(); absent(X[:, 2] - X[:, 1], rise, 'weighting, bounds set at the size of the rise with rarity')

print('\n===== 5. Memorization values, (kept when in training) - (kept when not), as in Feldman & Zhang Eq. 1')
R = load(here / 'results' / 'blood.json')['memorization']; I = np.array([r['inside'] for r in R]); use = ~I.all(1); F = np.array([r['fold'] for r in R])[use]; don = np.array([r['donor'] for r in R])[use]
for a in ['low', 'weighted']:
    K = np.array([r[a] for r in R]); v = (np.nanmean(np.where(I, K, np.nan)[use], 1) - np.nanmean(np.where(~I, K, np.nan)[use], 1)); print(f"  {'uniform' if a == 'low' else 'weighted'} loss: {len(v)} cells, mean {v.mean():.3f}, median {np.median(v):.3f}, smallest {v.min():.3f} | above their 0.25 cutoff: {100 * (v >= .25).mean():.1f}% of cells | training donors, all above zero: {all(v[don == q].mean() > 0 for q in set(don))} ({len(set(don))} donors)")

print('\n===== 7. Why 1,328 blood cells ranked higher with smaller margins: margin = position x (1 / distance), split with Das Gupta Eqs. 2.7 and 2.8')
R = load(here / 'results' / 'blood.json')['margins']; F = np.array([r['fold'] for r in R]); get = lambda a, k: np.array([r[a][k] for r in R]); rank = get('weighted', 'rank').mean(1) - get('low', 'rank').mean(1); dm = get('weighted', 'margin').mean(1) - get('low', 'margin').mean(1); S = (rank > 1e-12) & (dm < -1e-12)
n0, n1, d0, d1 = get('low', 'top'), get('weighted', 'top'), get('low', 'bottom'), get('weighted', 'bottom'); top = ((n1 - n0) * (1 / d0 + 1 / d1) / 2).mean(1); bot = ((1 / d1 - 1 / d0) * (n0 + n1) / 2).mean(1)
print(f'  all {S.sum()} cells: margin {dm[S].sum():+.1f} = position {top[S].sum():+.1f} + distance over all dimensions {bot[S].sum():+.1f}')
for k in range(4): s = S & (F == k); print(f'   fold {k + 1}: {s.sum()} cells, margin {dm[s].sum():+.1f} = position {top[s].sum():+.1f} + distance {bot[s].sum():+.1f}')

print('\n===== 8. 140 or 500 training cells at the same number of false positives (as in an NP comparison: fixed type I error, compare type II)')
E = [r for r in load(here / 'results' / 'blood.json')['examples'] if r['donor']]; L = sorted({r['donor'] for r in E})
for k in ['140', '500']: donors([np.mean([r['missed_matched'][k]['500'] / r['cells'] - r['missed_matched'][k]['140'] / r['cells'] for r in E if r['donor'] == v]) for v in L], f"change in miss rate, both at the {k}-cell model's false positives")
for q in ['0.005', '0.01', '0.02', '0.05']: donors([np.mean([r['missed_at_rate'][q]['500'] / r['cells'] - r['missed_at_rate'][q]['140'] / r['cells'] for r in E if r['donor'] == v]) for v in L], f'change in miss rate, both at exactly {100 * float(q):.1f}% false positives')
print('   cells per donor', {v: next(r['cells'] for r in E if r['donor'] == v) for v in L})
