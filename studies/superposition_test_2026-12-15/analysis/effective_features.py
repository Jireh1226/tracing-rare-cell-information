"""Applies the answer fixed in PLAN_PUBLISHED.md, Test 2 (Bereska et al., Transactions on Machine Learning Research, 2025) to the two effective-features files."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1] / 'results'; arms = ['high', 'low', 'weighted']; names = dict(study='marrow network (ReLU output)', linear_output='same network, linear output', pca='PCA')
def ci(v): v = np.asarray(v, float); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return v.mean(), v.mean() - h, v.mean() + h
t = json.loads((here / 'effective_features_toy.json').read_text()); Z = np.array([np.mean(r['psi']) for r in t]); print(f"THE AUTHORS' OWN CHECK, {len(t)} toy networks with 20 features and 5 neurons: correlation of the measure with the one read from the weights (they report 0.94)")
for k, w in [('weights_l1', 'their measure on the weights, summed absolute weights'), ('weights_norm', 'their measure on the weights, weight norms'), ('frobenius', 'squared weight norm')]: x = np.array([r[k] for r in t]); print(f'   {w}: r = {np.corrcoef(Z, x)[0, 1]:.2f}, rank correlation {stats.spearmanr(Z, x)[0]:.2f} | weights {x.min():.1f} to {x.max():.1f}, activations {Z.min():.1f} to {Z.max():.1f}')
d = json.loads((here / 'effective_features.json').read_text()); main = {}
for r in d:
    if r['size'] == 32 and r['l1'] == .1: main.setdefault((r['model'], r['scaling'], r['fold'], r['seed'], r['arm']), {})[r['sae_seed']] = r
print('\nEFFECTIVE FEATURES PER NEURON (superposition is above 1). 32 sparse features, penalty 0.1, three starts'); above = {}
for sc in ['centered', 'as_is']:
    print(f"\nactivations {'centered, mean squared norm of one' if sc == 'centered' else 'as they are'}")
    for k in names:
        q = {x[2:]: np.mean([r['psi'] for r in v.values()]) for x, v in main.items() if x[:2] == (k, sc) and len(v) == 3}; seeds = sorted({x[1] for x in q}); M = np.array([[[q[f, s, a] for a in arms] for s in seeds] for f in range(3)]); cell = [[ci(M[f, :, a]) for a in range(3)] for f in range(3)]; v = [r for x, v in main.items() if x[:2] == (k, sc) for r in v.values()]
        print(f"   {names[k]:32s}{len(q)} networks: {M.mean():.2f} (lowest {M.min():.2f}, highest {M.max():.2f}) | by fold {np.round(M.mean((1, 2)), 2).tolist()} | 5%, 0.5%, weighted {np.round(M.mean((0, 1)), 2).tolist()} | above 1 in {(M > 1).sum()} | lowest interval bound {min(c[1] for r in cell for c in r):.2f} | features in use {np.mean([r['used'] for r in v]):.0f}, share rebuilt {np.mean([r['rebuilt'] for r in v]):.2f}")
        if k == 'study': above[sc] = bool((M.mean((1, 2)) > 1).all()); R = M.mean(0); print('      change with rarity', ' '.join(f'{x:+.3f}' for x in ci(R[:, 1] - R[:, 0])), '| with weighting', ' '.join(f'{x:+.3f}' for x in ci(R[:, 2] - R[:, 1])))
print('\nABOVE 1 IN EVERY FOLD:', {k: 'YES' if v else 'NO' for k, v in above.items()}, '| ANSWER:', 'THE TWO SCALINGS DISAGREE, TEST 1 DECIDES' if len(set(above.values())) == 2 else 'YES' if all(above.values()) else 'NO')
print('\nother dictionary sizes and penalties, centered, 5% condition, five seeds, one start (features per neuron; share rebuilt)')
for k in names:
    for size in [16, 32, 64, 128]: print(f'   {names[k]:32s}{size:4d}: ' + ' | '.join(f"penalty {l}: {np.mean([r['psi'] for r in s]):.2f} ({np.mean([r['rebuilt'] for r in s]):.2f})" for l in [.01, .1, 1.] for s in [[r for r in d if r['model'] == k and r['size'] == size and r['l1'] == l and r['scaling'] == 'centered' and r['arm'] == 'high' and r['seed'] < 10005 and r['sae_seed'] == 0]] if s))
