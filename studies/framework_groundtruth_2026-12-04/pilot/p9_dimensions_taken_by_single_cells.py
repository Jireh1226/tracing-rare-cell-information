# Read-only: parameter-free count of code dimensions taken by weighted cells, from the natural-frequency spectrum. Prints only.
import json, sys, numpy as np
from pathlib import Path
OUT = Path('/work/rare-cell-study/robustness_extension_2026-11-19/step2_rarity/output')
rows = json.loads(sys.stdin.read())
T = {(r['target'], r['fold'], r['draw'], r['cond']): r for r in rows}
res = {}
for target in ['gdT', 'MAIT']:
    for (w, nat, n1) in [('AW', 'A', 140), ('CW', 'C', 50)]:
        pred, obs, base = [], [], []
        for f in range(4):
            for d in range(3):
                ev = np.load(OUT / target / f'fold{f}_draw{d}' / f'models_{nat}.npz')['eigenvalues'].astype(float)
                r = T[(target, f, d, w)]
                spike = r['pi'] / n1 * r['tau2']
                bg = ev[:50] * (1 - r['pi']) / (1 - T[(target, f, d, nat)]['pi'])     # background eigenvalues after its weight share falls
                slots = int((bg < spike).sum())
                pred.append(min(n1 - 1, slots) + r['pi'] * 50 * 0)                     # dimensions taken by individual cells
                obs.append(r['lev']); base.append(r['pi'] * 50)
        print('%s %s: spike / natural eigenvalue 51 = %.2f | predicted dimensions taken by single cells %.1f (range %d to %d) | observed leverage %.1f (range %.1f to %.1f), of which %.1f expected for any 5%% group | rank correlation over 12 fits %.2f' % (
            target, w, np.mean([T[(target, f, d, w)]['pi'] / n1 * T[(target, f, d, w)]['tau2'] / np.load(OUT / target / f'fold{f}_draw{d}' / f'models_{nat}.npz')['eigenvalues'][50] for f in range(4) for d in range(3)]),
            np.mean(pred), min(pred), max(pred), np.mean(obs), min(obs), max(obs), np.mean(base), np.corrcoef(np.argsort(np.argsort(pred)), np.argsort(np.argsort(obs)))[0, 1]))
ev = np.load(OUT / 'gdT' / 'fold0_draw0' / 'models_A.npz')['eigenvalues'].astype(float)
print('natural spectrum, one fit (eigenvalues 1, 5, 10, 20, 30, 40, 50, 51, 100, 200):', np.round(ev[[0, 4, 9, 19, 29, 39, 49, 50, 99, 199]], 2))
