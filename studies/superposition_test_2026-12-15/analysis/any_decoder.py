"""Applies the answer fixed in ADDENDUM_PUBLISHED.md: the same flexible decoder for the marrow network, the linear-output network and PCA."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1]; d = json.loads((here / 'results' / 'any_decoder.json').read_text()); arms = ['high', 'low', 'weighted']; names = dict(study='marrow network (ReLU output)', linear_output='same network, linear output', pca='PCA')
R = {(r['model'], r['fold'], r['seed'], r['arm']): r for r in d if r['model'] != 'genes'}; seeds = sorted({k[2] for k in R}); G = {r['fold']: r['genes'] for r in d if r['model'] == 'genes'}
A = lambda k, key: np.array([[[R[k, f, s, a][key] for a in arms] for s in seeds] for f in range(3)], float)
def ci(v): v = np.asarray(v, float); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return v.mean(), v.mean() - h, v.mean() + h
print(f'{len(seeds)} seeds, 3 folds, 3 conditions. Any decoder: the model\'s own, linear, or the flexible one. R2 of at least 0.5 in cells from held-out donors')
for k, w in names.items():
    n = np.array([[[(np.array(R[k, f, s, a]['programs_flexible']) >= .5).sum() for a in arms] for s in seeds] for f in range(3)])
    print(f"{w:32s}genes recovered {A(k, 'genes_any').mean():.0f} (lowest {A(k, 'genes_any').min():.0f}), linear decoder {A(k, 'genes_linear').mean():.0f}, flexible decoder alone {A(k, 'genes_flexible').mean():.0f} | in nonlinear superposition {A(k, 'genes_nonlinear_any').mean():.0f} (lowest {A(k, 'genes_nonlinear_any').min():.0f}, highest {A(k, 'genes_nonlinear_any').max():.0f}), by fold {np.round(A(k, 'genes_nonlinear_any').mean((1, 2))).tolist()}, own decoder only {A(k, 'genes_nonlinear_own').mean():.0f} | programs recovered {A(k, 'programs_any').mean():.1f} of 20 (flexible {n.mean():.1f}), nonlinear {A(k, 'programs_nonlinear_any').mean():.1f} (lowest {A(k, 'programs_nonlinear_any').min():.0f}) | by condition {np.round(A(k, 'genes_nonlinear_any').mean((0, 1))).tolist()}")
ok = True
for k in ['linear_output', 'pca']:
    g = (A('study', 'genes_nonlinear_any') - A(k, 'genes_nonlinear_any')).mean(2); e = [ci(g[f]) for f in range(3)]; ok &= all(v[1] > 0 for v in e); p = (A('study', 'programs_nonlinear_any') - A(k, 'programs_nonlinear_any')).mean(2); print(f"marrow network minus {names[k]}: genes", ' | '.join(f'fold {f + 1} {v[0]:+.0f} [{v[1]:+.0f}, {v[2]:+.0f}]' for f, v in enumerate(e)), '| programs', ' | '.join(f'{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]' for v in [ci(p[f]) for f in range(3)]))
print('THE MARROW NETWORK HOLDS MORE IN NONLINEAR SUPERPOSITION THAN PCA AND THE LINEAR-OUTPUT NETWORK:', 'YES' if ok else 'NO'); print('PCA ALSO MEETS THE DEFINITION WITH A FLEXIBLE DECODER:', 'YES' if A('pca', 'genes_nonlinear_any').min() > 0 else 'NO')
print('\ncDC2 genes, flexible decoder, R2 at 5%, 0.5%, weighted')
for name in ['FCER1A', 'CD1C', 'CLEC10A', 'HLA-DQA1']:
    print('  ', name, {names[k]: np.round(np.nanmean([[[R[k, f, s, a]['flexible'][G[f].index(name)] if name in G[f] else np.nan for a in arms] for s in seeds] for f in range(3)], (0, 1)), 2).tolist() for k in names})
