"""Deterministic tests of readout selection, metrics and standardization."""
import numpy as np
from run_completion import arrays, fit_ridge, metrics, dmse

rng = np.random.default_rng(19)
z = {k: rng.normal(size=(n, 50)) for k, n in [('training', 400), ('validation', 120), ('test', 140)]}
w = rng.normal(size=(50, 3))
y = {k: a @ w + 3 for k, a in z.items()}
scaled, yt, (_, _, ym, ys) = arrays(z, y)
dv = np.repeat(['v1', 'v2'], 60)
tv = np.ones(120, dtype=bool)
coef, sel = fit_ridge(scaled, yt, y['validation'], dv, tv, ym, ys)
assert sel['alpha'] == 0
pred = scaled['test'] @ coef * ys + ym
assert np.max(np.abs(pred - y['test'])) < 1e-9
ds = np.repeat(['s1', 's2'], 70)
ts = np.ones(140, dtype=bool)
score = metrics(y['test'], y['test'] + 2, ds, ts)
assert np.isclose(score['target_mse'], 4)
assert all(np.allclose(r['bias2'], 4) and np.allclose(r['centered_error'], 0) for r in score['donors'])
assert np.isclose(dmse(y['test'], y['test'] + 2, ds, ts), 4)
# Held-out outcomes do not enter scaling or fitting.
changed = dict(y, test=y['test'] + 1000)
scaled2, yt2, pars2 = arrays(z, changed)
assert np.array_equal(yt, yt2)
assert np.array_equal(ym, pars2[2])
print('UNIT_TESTS_PASSED', flush=True)
