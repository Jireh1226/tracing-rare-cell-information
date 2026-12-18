"""Applies the rule in PLAN.md to results/marrow.json. The thresholds are the ones written there."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1]
d = json.loads((here / 'results' / 'marrow.json').read_text())
arms = ['high', 'low', 'weighted']
prog = {r['fold']: r for r in d if r['model'] == 'programs'}
dc = {f: prog[f]['top'].index('cDC2') for f in prog}
of = lambda **k: [r for r in d if all(r.get(a) == b for a, b in k.items())]
total = lambda r, test, which=0: sum(r['score'][test][which])
passed = {}

print('===== 1. saved networks, never retrained: total R2 over 20 programs (linear limit 8)')
ok = []
for f in range(3):
    R = of(model='original', checkpoint='selected.npz', fold=f)
    v = np.array([total(r, 'shuffled') for r in R])
    ok += [v.mean() > 10, v.min() > 8]
    by = ' '.join(f"{np.mean([total(r, 'shuffled') for r in R if r['arm'] == a]):.2f}" for a in arms)
    print(f"   fold {f}: shuffled cells {v.mean():.2f} (lowest {v.min():.2f}, highest {v.max():.2f}, {len(v)} networks) | by condition {by}"
          f" | real cells {np.mean([total(r, 'natural') for r in R]):.2f} | best linear readout, shuffled {np.mean([total(r, 'shuffled', 1) for r in R]):.2f}")
passed['1 saved networks'] = all(ok)

print('===== 2 and 3. same network trained on rearranged programs, tested on held-out cells arranged the same way')
names = ['natural', 'shuffled', 'q2', 'q4', 'q8', 'q16', 'dense', 'shuffled_floored', 'dense_floored']
T = {n: np.array([[total(of(model='arranged', trained_on=n, fold=f, seed=s)[0], n) for s in range(10000, 10005)] for f in range(3)]) for n in names}
P = {n: np.array([[sum(of(model='arranged', trained_on=n, fold=f, seed=s)[0]['pca_floored'][n][0]) for s in range(10000, 10005)] for f in range(3)]) for n in names}
L = {n: np.array([[sum(of(model='arranged', trained_on=n, fold=f, seed=s)[0]['pca'][n][0]) for s in range(10000, 10005)] for f in range(3)]) for n in names}
C = {n: np.mean([(np.array(r['score'][n][0]) >= .5).sum() for r in of(model='arranged', trained_on=n)]) for n in names}
label = dict(natural='real cells', shuffled='independent, as sparse as real', q2='two cells mixed', q4='four mixed', q8='eight mixed', q16='sixteen mixed', dense='dense (Gaussian)', shuffled_floored='independent, floored at zero', dense_floored='dense, floored at zero')
for n in names:
    print(f"   {label[n]:32s} network {T[n].mean():5.2f} (by fold {' '.join(f'{v:.2f}' for v in T[n].mean(1))}; lowest {T[n].min():.2f}, highest {T[n].max():.2f}) | programs at least half recovered {C[n]:4.1f} | PCA {L[n].mean():.2f}, floored {P[n].mean():.2f}")
passed['2 independent programs'] = bool((T['shuffled'] > 8).all())
passed['3 dense falls to the limit'] = bool((T['dense'].mean(1) <= 8).all())
print('   a network trained on dense cells, tested on sparse shuffled cells:', round(np.mean([total(r, 'shuffled') for r in of(model='arranged', trained_on='dense')]), 2))

print('===== 4. PCA on the shuffled cells')
v = np.array([[np.mean([sum(r['score_floored']['shuffled'][0]) for r in of(model='pca', fold=f, arm=a)]) for a in arms] for f in range(3)])
print('   output floored at zero, fold x condition', np.round(v, 2).tolist(), '| not floored', np.round(np.mean([sum(r['score']['shuffled'][0]) for r in of(model='pca')]), 2))
passed['4 PCA stays below 10'] = bool((v.mean(1) < 10).all())
print('\nRULE:', passed, '\nSUPERPOSITION:', 'YES' if all(passed.values()) else 'NO')

print('\n===== second question: average precision, cDC2 against all marrow, eight donors weighted equally, same five seeds')
def ap(model, key, **k):
    out = np.zeros((5, 3))
    for i, s in enumerate(range(10000, 10005)):
        for j, a in enumerate(arms):
            out[i, j] = np.mean(np.concatenate([of(model=model, fold=f, seed=s, arm=a, **k)[0][key] for f in range(3)]))
    return out
def byfold(model, key, **k):
    return np.array([[np.mean([r[key] for r in of(model=model, fold=f, arm=a, **k)]) for a in arms] for f in range(3)])
kinds = [('ReLU network (study)', 'original', dict(checkpoint='checkpoint_0100.npz')), ('same network, linear output', 'linear_output', {}), ('PCA', 'pca', {})]
fall = {}
for name, model, k in kinds:
    for key in ['ap_activations', 'ap_output']:
        x, y = ap(model, key, **k), byfold(model, key, **k)
        c = x[:, 1] - x[:, 0]; h = stats.t.ppf(.975, 4) * c.std(ddof=1) / 5 ** .5
        fall[model, key] = (c.mean(), y[:, 1] - y[:, 0])
        print(f'   {name:30s}{key:16s}' + ' '.join(f'{v:.3f}' for v in x.mean(0)) + f' | rarity {c.mean():+.3f} [{c.mean() - h:+.3f},{c.mean() + h:+.3f}] | by fold {np.round(y[:, 1] - y[:, 0], 3).tolist()} | weighting {(x[:, 2] - x[:, 1]).mean():+.3f}')
a, b = fall['linear_output', 'ap_activations'], fall['original', 'ap_activations']
no = bool((a[1] < 0).all() and a[0] <= .5 * b[0])
print('DOES SUPERPOSITION CAUSE THE LOSS:', 'NO' if no else 'YES', f'(without it the fall is {a[0]:+.3f}, with it {b[0]:+.3f})')

print('\n===== third question: dendritic program recovered by each network from its own output, real held-out cells')
def dend(model, score='score', **k):
    return np.array([[[of(model=model, fold=f, seed=s, arm=a, **k)[0][score]['natural'][0][dc[f]] for a in arms] for s in range(10000, 10005)] for f in range(3)])
X = {name: dend(model, **k) for name, model, k in kinds}
for name in X:
    x = X[name]; print(f"   {name:30s}" + ' '.join(f'{v:.3f}' for v in x.mean((0, 1))) + f" | change with rarity by fold {np.round((x[:, :, 1] - x[:, :, 0]).mean(1), 3).tolist()} | with weighting {(x[:, :, 2] - x[:, :, 1]).mean():+.3f}")
r_, l_ = [X[n][:, :, 1] - X[n][:, :, 0] for n in ['ReLU network (study)', 'same network, linear output']]
yes = bool((r_.mean(1) > l_.mean(1)).all() and (r_ > l_).sum() >= 14)
print('DOES SUPERPOSITION PROTECT THE RARE PROGRAM:', 'YES' if yes else 'NO', f'(loses less in {(r_ > l_).sum()} of 15 pairs)')

print('\n===== also recorded')
for f in range(3):
    R = of(model='hidden', fold=f); print(f"   newer model with a ReLU in the hidden layer, fold {f}: shuffled {np.mean([total(r, 'shuffled') for r in R]):.2f} (lowest {min(total(r, 'shuffled') for r in R):.2f}) | real cells {np.mean([total(r, 'natural') for r in R]):.2f}")
print('   saved networks, shuffled cells floored at zero, by fold', [round(np.mean([total(r, 'shuffled_floored') for r in of(model='original', checkpoint='selected.npz', fold=f)]), 2) for f in range(3)])
print('   share of program scores above two standard deviations, by fold', [round(np.mean(prog[f]['on_share']), 3) for f in range(3)], '| excess kurtosis, median', [round(float(np.median(prog[f]['kurtosis'])), 1) for f in range(3)])
print('   shuffled cells: share of values below zero', [round(prog[f]['negative_share_of_values'], 3) for f in range(3)], '| their share of the squared size', [round(prog[f]['negative_share_of_square'], 3) for f in range(3)])
saved = {(r['fold'], r['seed']): total(r, 'natural') for r in of(model='original', checkpoint='checkpoint_0100.npz', arm='high')}
print('   my retraining on real cells against the saved networks, real cells:', round(T['natural'].mean(), 2), 'and', round(np.mean(list(saved.values())), 2), '| largest difference in any fit', round(max(abs(T['natural'][f, i] - saved[f, s]) for f in range(3) for i, s in enumerate(range(10000, 10005))), 3))
