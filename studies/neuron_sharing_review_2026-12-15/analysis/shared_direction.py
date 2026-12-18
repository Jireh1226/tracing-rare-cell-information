"""What the dendritic program shares its direction with, and what that does to other cells. Reads results/jarvis_eval9.json."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1]
d = json.loads((here / 'results' / 'jarvis_eval9.json').read_text())
arms = ['high', 'low', 'weighted']
prog = {r['fold']: r for r in d if r['model'] == 'programs'}
fits = {(r['model'], r['fold'], r['seed'], r['arm']): r for r in d if r['model'] != 'programs'}
new, seen = list(range(10005, 10040)), list(range(10000, 10005))
mono = ['CD14 Mono', 'CD16 Mono', 'Late ProMono']

def table(model, seeds, get):
    "seed x arm, averaged over the folds that have a value"
    return np.array([[np.nanmean([get(f, fits[model, f, s, a]) for f in range(3)]) for a in arms] for s in seeds])

def line(name, x):
    out = f'   {name:68s}' + ' '.join(f'{v:+.3f}' for v in x.mean(0))
    for label, (i, j) in {'rarity': (0, 1), 'weighting': (1, 2)}.items():
        c = x[:, j] - x[:, i]
        h = stats.t.ppf(.975, len(c) - 1) * c.std(ddof=1) / len(c) ** .5
        out += f' | {label} {c.mean():+.3f} [{c.mean() - h:+.3f},{c.mean() + h:+.3f}] up {(c > 0).sum()}/{len(c)}'
    print(out)

print('conditions in order: 1,000 cDC2 at 5%, 100 at 0.5%, the same 100 at 5% of the loss')
print('===== check against the earlier pass (35 new seeds)')
line('dendritic program, best linear readout, R2', table('original', new, lambda f, r: r['linear_r2']))
line('dendritic program, ReLU output, R2', table('original', new, lambda f, r: r['own_r2']))

print('===== cosine of the dendritic program with each other program: in the 2,000 genes, then in the eight neurons')
for f in range(3):
    p = prog[f]
    net = np.array([[fits['original', f, s, a]['cos'] for a in arms] for s in new]).mean(0)
    pca = np.array([[fits['pca', f, s, a]['cos'] for a in arms] for s in seen]).mean(0)
    print(f'  fold {f}: score correlation across test cells before decorrelation, largest |value| '
          f"{max(abs(v) for k, v in enumerate(p['score_corr_before_decorrelation']) if k != p['dendritic']):.3f}")
    for k in np.argsort(-np.abs(net[0])):
        if k == p['dendritic']:
            continue
        if abs(net[0, k]) < .45 and p['top'][k] not in mono:
            continue
        print(f"     {p['top'][k]:26s} genes {p['gene_cos'][k]:+.3f} | neurons " + ' '.join(f'{v:+.3f}' for v in net[:, k])
              + ' | PCA scores ' + ' '.join(f'{v:+.3f}' for v in pca[:, k])
              + f" | score correlation {p['score_corr_before_decorrelation'][k]:+.3f}")
others = {f: [k for k in range(20) if k != prog[f]['dendritic']] for f in range(3)}
monos = {f: [k for k in range(20) if prog[f]['top'][k] in mono] for f in range(3)}
rms = lambda v: float(np.sqrt(np.mean(np.square(v))))
for key, label in [('cos', 'as found'), ('cos_adjusted', 'profiles matched to the decorrelated scores')]:
    g = 'gene_' + key
    print(f'  averaged over folds, {label}')
    print(f"   {'genes: mean cosine with the monocyte programs':68s}{np.mean([np.mean([prog[f][g][k] for k in monos[f]]) for f in range(3)]):+.3f}")
    print(f"   {'genes: typical (rms) cosine with the other 19':68s}{np.mean([rms([prog[f][g][k] for k in others[f]]) for f in range(3)]):+.3f}")
    for model, seeds in [('original', new), ('pca', seen)]:
        line(f'{model}: mean cosine with the monocyte programs', table(model, seeds, lambda f, r: np.mean([r[key][k] for k in monos[f]])))
        line(f'{model}: typical (rms) cosine with the other 19', table(model, seeds, lambda f, r: rms([r[key][k] for k in others[f]])))

print('===== dendritic score by cell type, as a share of the score in cDC2 cells')
types = ['cDC2', 'Pre-cDC', 'Late ProMono', 'CD14 Mono', 'CD16 Mono', 'pDC', 'GMP-Neut']
print('  cells per fold in the 6,000:', {t: [prog[f]['size'].get(t, 0) for f in range(3)] for t in types})
for t in types[1:]:
    print(f'  {t}')
    truth = np.nanmean([prog[f]['truth'].get(t, np.nan) / prog[f]['truth']['cDC2'] for f in range(3)])
    print(f"   {'measured':68s}{truth:+.3f}")
    for model, seeds in [('original', new), ('pca', seen)]:
        for key, label in [('linear', 'best linear readout'), ('own', 'ReLU output')]:
            line(f'{model}: {label}', table(model, seeds, lambda f, r: r[key].get(t, np.nan) / r[key]['cDC2']))
print('  cDC2 itself, predicted score divided by measured score')
for model, seeds in [('original', new), ('pca', seen)]:
    for key, label in [('linear', 'best linear readout'), ('own', 'ReLU output')]:
        line(f'{model}: {label}', table(model, seeds, lambda f, r: r[key]['cDC2'] / prog[f]['truth']['cDC2']))

print('===== same five seeds for the network and PCA, monocyte score as a share of the cDC2 score')
for t in ['CD14 Mono', 'CD16 Mono']:
    for model in ['original', 'pca']:
        for key, label in [('linear', 'best linear readout'), ('own', 'ReLU output')]:
            line(f'{t}, {model}: {label}', table(model, seen, lambda f, r: r[key][t] / r[key]['cDC2']))
print('===== by fold, original model, 35 new seeds: mean in each condition, seeds up with rarity, seeds down with weighting')
for t in ['CD14 Mono', 'CD16 Mono']:
    for key, label in [('linear', 'best linear readout'), ('own', 'ReLU output')]:
        for f in range(3):
            x = np.array([[fits['original', f, s, a][key][t] / fits['original', f, s, a][key]['cDC2'] for a in arms] for s in new])
            print(f'   {t}, {label}, fold {f}: ' + ' '.join(f'{v:+.3f}' for v in x.mean(0))
                  + f' | measured {prog[f]["truth"][t] / prog[f]["truth"]["cDC2"]:+.3f} | up {(x[:, 1] > x[:, 0]).sum()}/35, down {(x[:, 2] < x[:, 1]).sum()}/35')
print('===== is it the monocytes or the cDC2 cells that change? scores divided by the measured cDC2 score, 35 new seeds')
for t in ['cDC2', 'CD14 Mono', 'CD16 Mono']:
    for key, label in [('linear', 'best linear readout'), ('own', 'ReLU output')]:
        line(f'original, {t}: {label}', table('original', new, lambda f, r: r[key][t] / prog[f]['truth']['cDC2']))
print('===== closest program pointing the same way, by fold (5% condition, 35 new seeds)')
for f in range(3):
    c = np.array([fits['original', f, s, 'high']['cos'] for s in new]).mean(0)
    k = max(others[f], key=lambda k: c[k])
    print(f"   fold {f}: {prog[f]['top'][k]}, cosine {c[k]:.3f}, angle {np.degrees(np.arccos(c[k])):.0f} degrees")
