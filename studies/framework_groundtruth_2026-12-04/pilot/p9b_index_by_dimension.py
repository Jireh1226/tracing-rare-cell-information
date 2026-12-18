import json, numpy as np
from pathlib import Path
OUT = Path('/work/rare-cell-study/robustness_extension_2026-11-19/step2_rarity/output')
rows = json.loads(ROWS); T = {(r['target'], r['fold'], r['draw'], r['cond']): r for r in rows}
for target in ['gdT', 'MAIT']:
    for (w, nat, n1) in [('AW', 'A', 140), ('CW', 'C', 50)]:
        out = {d: [] for d in [5, 10, 25, 50, 100, 199]}
        for f in range(4):
            for dr in range(3):
                ev = np.load(OUT / target / f'fold{f}_draw{dr}' / f'models_{nat}.npz')['eigenvalues'].astype(float)
                spike = .05 / n1 * T[(target, f, dr, w)]['tau2']
                for d in out: out[d].append(spike / ev[d])
        print(target, w, 'index at 5% loss share by code dimension:', {('200' if d == 199 else str(d)): round(float(np.mean(v)), 2) for d, v in out.items()}, '(the entry for 200 uses eigenvalue 200, the last one saved)')
ev = np.mean([np.load(OUT / 'gdT' / f'fold{f}_draw{dr}' / 'models_A.npz')['eigenvalues'].astype(float) for f in range(4) for dr in range(3)], 0)
print('mean natural spectrum, eigenvalues 6, 11, 26, 51, 101, 200:', np.round(ev[[5, 10, 25, 50, 100, 199]], 2))
