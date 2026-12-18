"""Applies the rule in PLAN.md for question 6, then the published tests: signed-ranks over donors (Demsar 2006) and two one-sided tests (Lakens 2017)."""
from pathlib import Path
import json, collections
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1]; d = [r for f in ('classifier.json', 'classifier_without_fitted.json') if (here / 'results' / f).exists() for r in json.loads((here / 'results' / f).read_text())]; arms = ['high', 'low', 'weighted']
def table(pick, drop=False):
    T = collections.defaultdict(list)
    for r in d:
        if r['without_fitted'] == drop:
            for v, a in zip(r['donors'], pick(r)): T[v, r['arm']].append(a)
    return np.array([[np.mean(T[v, a]) for a in arms] for v in sorted({k[0] for k in T})])
val = lambda r: min(r['settings'], key=lambda s: s['validation_loss'])['test']; vap = lambda r: max(r['settings'], key=lambda s: s['validation_ap'])['test']; top = lambda r: max(r['settings'], key=lambda s: np.mean(s['test']))['test']
for name, t in [('logistic regression, as in the report', table(lambda r: r['saved']['logistic'])), ('neural network, as in the report', table(lambda r: r['saved']['MLP'])), ('NEURAL NETWORK, RETUNED', table(val)), ('recorded: chosen by validation AP', table(vap)), ('recorded: best setting on the test donors', table(top)), *([('recorded: retuned, without the fitted rare cells', table(val, True)), ('recorded: best on test donors, without them', table(top, True))] if any(r['without_fitted'] for r in d) else [])]:
    g = t[:, 2] - t[:, 1]; print(f'{name:50s} AP {t.mean(0)[0]:.3f} {t.mean(0)[1]:.3f} {t.mean(0)[2]:.3f} | weighting {g.mean():+.3f}, up in {(g > 0).sum()} of 8 donors {np.round(g, 3).tolist()}')
t = table(val); g = t[:, 2] - t[:, 1]; print('A NEURAL-NETWORK CLASSIFIER BENEFITS FROM WEIGHTING:', 'YES' if g.mean() >= .05 and (g > 0).sum() >= 7 else 'NO')
print(f"   signed-ranks test over 8 donors: p = {stats.wilcoxon(g).pvalue:.3f}"); m, e = g.mean(), g.std(ddof=1) / 8 ** .5; lo, hi = m - stats.t.ppf(.95, 7) * e, m + stats.t.ppf(.95, 7) * e; print(f"   equivalence to no benefit, bounds of 0.05 AP: 90% interval [{lo:+.3f}, {hi:+.3f}]", 'lies inside: shown to be smaller than 0.05' if -.05 < lo and hi < .05 else 'does not lie inside', f'| one-sided p that the gain is below 0.05: {stats.t.cdf((m - .05) / e, 7):.4f}')
f = t[:, 1] - t[:, 0]; print(f"   fall with rarity {f.mean():+.3f}, down in {(f < 0).sum()} of 8 donors, p = {stats.wilcoxon(f).pvalue:.3f}"); L = table(lambda r: r['saved']['logistic']); h = L[:, 2] - t[:, 2]; print(f"   weighted encoder, logistic minus retuned network: {h.mean():+.3f}, higher in {(h > 0).sum()} of 8 donors, p = {stats.wilcoxon(h).pvalue:.3f}")
c = collections.Counter((s['lr'], s['penalty'], s['direct']) for r in d if not r['without_fitted'] for s in [min(r['settings'], key=lambda s: s['validation_loss'])]); print('settings chosen most often (rate, penalty, direct path):', c.most_common(5))
