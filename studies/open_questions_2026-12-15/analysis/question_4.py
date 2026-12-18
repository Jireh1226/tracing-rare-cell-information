"""Applies the rule in PLAN.md for question 4."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1]; d = json.loads((here / 'results' / 'sharing.json').read_text()); arms = ['high', 'low', 'weighted']; seeds = sorted({r['seed'] for r in d}); V = {(r['fold'], r['seed'], r['arm']): np.mean(r['sharing']) for r in d}
X = np.array([[[V[f, s, a] for a in arms] for f in range(3)] for s in seeds]); print(len(d), 'networks,', len(seeds), 'seeds | undefined scores', int(np.isnan(X).sum())); print('mean sharing at 5%, 0.5% and 0.5% weighted:', np.round(np.nanmean(X, (0, 1)), 4).tolist(), '| by fold', np.round(np.nanmean(X, 0), 3).tolist())
for name, i, j, sign in [('RARITY RAISES SHARING', 1, 0, 1), ('WEIGHTING LOWERS SHARING', 2, 1, -1)]:
    c = X[:, :, i] - X[:, :, j]; v = c.mean(1); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; f = c.mean(0); e = stats.t.ppf(.975, len(v) - 1) * c.std(0, ddof=1) / len(v) ** .5
    print(f'{name}: change {v.mean():+.4f} [{v.mean() - h:+.4f}, {v.mean() + h:+.4f}] | by fold', [f'{a:+.4f} [{a - b:+.4f}, {a + b:+.4f}]' for a, b in zip(f, e)], f'| predicted direction in {int((sign * c > 0).sum())} of {c.size} pairs | spread of one pair {c.std(ddof=1):.3f} |', 'YES' if sign * v.mean() - h > 0 and (sign * f > 0).all() else 'NO')
