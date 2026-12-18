"""Applies the readings in ADDENDUM.md to results/sensitivity.json."""
from pathlib import Path
import json
import numpy as np
here = Path(__file__).resolve().parents[1]
d = json.loads((here / 'results' / 'sensitivity.json').read_text()); m = json.loads((here / 'results' / 'marrow.json').read_text())
tot = lambda r, test: sum(r['score'][test][0]); folds = range(3)
print('A. network trained on cells with at most one program on')
A = {t: np.array([[tot(r, t) for r in d if r['check'] == 'A' and r['fold'] == f] for f in folds]) for t in ['exclusive', 'shuffled']}
for t in A: print(f"   tested on {t:10s} {A[t].mean():.2f} by fold {np.round(A[t].mean(1), 2).tolist()} lowest {A[t].min():.2f} highest {A[t].max():.2f} | PCA floored {np.mean([sum(r['pca_floored'][t][0]) for r in d if r['check'] == 'A']):.2f}")
S = {f: [tot(r, 'shuffled') for r in m if r['model'] == 'original' and r['checkpoint'] == 'selected.npz' and r['fold'] == f] for f in folds}
print('   for comparison, the saved networks on the same shuffled cells by fold', [round(float(np.mean(S[f])), 2) for f in folds])
print('   THE TEST SEES SUPERPOSITION AMONG PROGRAMS THAT EXCLUDE EACH OTHER:', 'YES' if (A['shuffled'] > 8).all() else 'NO')
print('B. saved networks, scores shuffled only among cells of one annotated type')
keep = []
for f in folds:
    R = [r for r in d if r['check'] == 'B' and r['fold'] == f]; n, w, s = [np.mean([tot(r, t) for r in R]) for t in ['natural', 'within', 'shuffled']]; keep.append((w - s) / (n - s))
    print(f'   fold {f}: real cells {n:.2f} | shuffled within type {w:.2f} | shuffled across all cells {s:.2f} | share of the gap kept {keep[-1]:.2f} ({len(R)} networks)')
print('   THE EXTRA RECOVERY COMES FROM CELL TYPE:', 'YES' if min(keep) >= .5 else 'NO, from links between programs inside cell types')
t = [r for r in d if r['check'] == 'type']; print('   recovery from knowing only the cell type, by fold', [round(sum(r['score']), 2) for r in t], 'of 20 |', [r['types'] for r in t], 'types')
for r in t: n = sum(r['on_per_cell']); print(f"   fold {r['fold']}: cells with 0, 1, 2, 3 or more programs on: real", [round(sum(r['on_per_cell'][a:b]) / n, 3) for a, b in [(0, 1), (1, 2), (2, 3), (3, 8)]], 'shuffled', [round(sum(r['on_per_cell_shuffled'][a:b]) / n, 3) for a, b in [(0, 1), (1, 2), (2, 3), (3, 8)]])
print('C. flexible regressor on shuffled cells')
C = {k: np.array([[sum(r['score']) for r in d if r['check'] == 'C' and r['fold'] == f and r['kind'] == k] for f in folds]) for k in ['network', 'pca']}; gap = (C['network'] - C['pca']).mean(1)
print(f"   from the network's activations {C['network'].mean():.2f} by fold {np.round(C['network'].mean(1), 2).tolist()} | from PCA scores {C['pca'].mean():.2f} by fold {np.round(C['pca'].mean(1), 2).tolist()} | difference by fold {np.round(gap, 2).tolist()}")
print('   THE ENCODER STORES EXTRA PROGRAMS ITS DECODER MISSES:', 'YES' if (gap >= .5).all() else 'NO')
