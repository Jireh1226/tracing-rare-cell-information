"""Applies the answers fixed in PLAN_PUBLISHED.md, Test 1 (Prieto et al., ICLR 2026) to results/published_definitions.json."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1]; d = json.loads((here / 'results' / 'published_definitions.json').read_text()); R = [r for r in d if r['model'] != 'gene_means']; arms = ['high', 'low', 'weighted']; words = dict(high='5%', low='0.5%', weighted='0.5% weighted')
names = dict(study='marrow network (ReLU output)', linear_output='same network, linear output', pca='PCA'); CUT = .5
def ci(v): v = np.asarray(v, float); h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return v.mean(), v.mean() - h, v.mean() + h
print('FEATURES = GENES (2,000 inputs, 8 neurons). Recovered: R2 of at least 0.5 in cells from held-out donors')
for k in names:
    r = [x for x in R if x['model'] == k]; g = lambda key: np.array([x[key] for x in r], float)
    print(f"\n{names[k]}, {len(r)} models\n   genes recovered by any decoder {g('genes_recovered').mean():.0f} (lowest {g('genes_recovered').min():.0f}, highest {g('genes_recovered').max():.0f}) | by a linear decoder {g('genes_linear').mean():.0f} (best possible linear decoder {g('genes_linear_best').mean():.0f}) | only by the network's own nonlinear decoder {g('genes_nonlinear').mean():.0f} (lowest {g('genes_nonlinear').min():.0f}, highest {g('genes_nonlinear').max():.0f})")
    print(f"   every recovered gene overlaps another: smallest of the largest overlaps {g('weakest_overlap').min():.2f} | mean R2 of recovered genes {g('own_of_recovered').mean():.2f} | recovered genes that are also recovered when switched on alone {g('recovered_alone').mean():.1f}")
    for f in range(3):
        print(f'   fold {f + 1}: ' + ' | '.join(f"{words[a]}: {np.mean([x['genes_recovered'] for x in r if x['fold'] == f and x['arm'] == a]):.0f} recovered, {np.mean([x['genes_nonlinear'] for x in r if x['fold'] == f and x['arm'] == a]):.0f} nonlinear" for a in arms))
S = [x for x in R if x['model'] == 'study']; yes = min(x['genes_recovered'] for x in S) > 8; low = min(ci([x['genes_nonlinear'] for x in S if x['fold'] == f and x['arm'] == a])[1] for f in range(3) for a in arms); non = min(x['genes_nonlinear'] for x in S) > 0 and low > 0
print('\nSUPERPOSITION (Definition 1, more than 8 genes in every network):', 'YES' if yes else 'NO'); print('NONLINEAR SUPERPOSITION (Definition 3, some genes in every network, interval above zero in every fold and condition):', 'YES' if non else 'NO', f'| lowest interval bound {low:.0f} genes')
print('\nFEATURES = 20 GENE PROGRAMS')
for k in names:
    r = [x for x in R if x['model'] == k]; own, lin, best = [np.array([x[q] for x in r]) for q in ('programs_own', 'programs_linear', 'programs_linear_best')]; rec = (own >= CUT) | (lin >= CUT); no = (own >= CUT) & (lin < CUT) & (best < CUT)
    print(f'{names[k]}: recovered {rec.sum(1).mean():.1f} of 20 (lowest {rec.sum(1).min()}) | by a linear decoder {(lin >= CUT).sum(1).mean():.1f} | nonlinear only {no.sum(1).mean():.1f} (lowest {no.sum(1).min()}) | models with more than 8 recovered: {(rec.sum(1) > 8).sum()} of {len(r)}')
    print('   nonlinear only, by fold and condition', [[round(float(no[[i for i, x in enumerate(r) if x['fold'] == f and x['arm'] == a]].sum(1).mean()), 1) for a in arms] for f in range(3)])
print('\nCHANGE WITH RARITY AND WEIGHTING IN THE NUMBER OF GENES (mean over folds for each seed, 40 seeds)')
for key in ['genes_recovered', 'genes_linear', 'genes_nonlinear']:
    V = np.array([[np.mean([x[key] for x in S if x['seed'] == s and x['arm'] == a]) for a in arms] for s in sorted({x['seed'] for x in S})]); a, b = ci(V[:, 1] - V[:, 0]), ci(V[:, 2] - V[:, 1]); print(f'   {key:16s} {np.round(V.mean(0), 1).tolist()} | rarity {a[0]:+.1f} [{a[1]:+.1f}, {a[2]:+.1f}] | weighting {b[0]:+.1f} [{b[1]:+.1f}, {b[2]:+.1f}]')
print('\nEXAMPLES, fold 1, 5%: genes recovered only by the nonlinear decoder, highest R2 first'); G = next(x for x in d if x['model'] == 'gene_means' and x['of'] == 'study' and x['fold'] == 0 and x['arm'] == 'high'); o, b = np.array(G['own'], float), np.array(G['best'], float)
for i in [i for i in np.argsort(-np.nan_to_num(o, nan=-9)) if b[i] < CUT][:14]: print(f"   {G['genes'][i]:10s} network {o[i]:.2f} | linear decoder {G['linear'][i]:.2f} | best linear {b[i]:.2f}")
print('\ncDC2 genes: mean R2 at 5%, 0.5% and weighted, network then best linear decoder')
for name in ['FCER1A', 'CD1C', 'CLEC10A', 'HLA-DRA', 'HLA-DQA1', 'LYZ', 'S100A9', 'MS4A1', 'CD3D', 'HBB']:
    q = []
    for f in range(3):
        for a in arms: G = next(x for x in d if x['model'] == 'gene_means' and x['of'] == 'study' and x['fold'] == f and x['arm'] == a); q.append((G['own'][G['genes'].index(name)], G['best'][G['genes'].index(name)]) if name in G['genes'] else (np.nan, np.nan))
    q = np.nanmean(np.array(q, float).reshape(3, 3, 2), 0); print(f'   {name:10s} network {np.round(q[:, 0], 2).tolist()} | linear {np.round(q[:, 1], 2).tolist()}')
