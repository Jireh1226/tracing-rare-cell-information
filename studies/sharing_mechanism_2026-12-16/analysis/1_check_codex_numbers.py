"""Codex's per-neuron numbers recomputed from observed.json, then the same for all eight neurons."""
from common import *
R, L = observed(), leaders(); C = lambda s, d, a: np.array(R[s, d, a]['target']['mean']); P = lambda s, d, a: np.array(R[s, d, a]['precursor']['mean']); ref = lambda s, d, a: R[s, d, a]['target']['ref']
print('45 networks, 8 donors. Columns: 5%, 0.5%, 0.5% weighted.\n')
print('-- numbers quoted in the request (increase in cDC2 marker MSE when the neuron is replaced by its training mean)')
line('cDC2 leader, MSE increase', table(lambda s, d, a: C(s, d, a)[L[s, d, a][0]]))
line('precursor leader, MSE increase', table(lambda s, d, a: C(s, d, a)[L[s, d, a][1]]))
line('other neurons, MSE increase, total', table(lambda s, d, a: np.maximum(C(s, d, a), 0).sum() - sum(np.maximum(C(s, d, a), 0)[list(set(L[s, d, a]))])))
line('all eight, MSE increase, total', table(lambda s, d, a: np.maximum(C(s, d, a), 0).sum()))
print('\n-- shares of cDC2 damage'); line('cDC2 leader share', table(lambda s, d, a: share(C(s, d, a))[L[s, d, a][0]])); line('precursor leader share', table(lambda s, d, a: share(C(s, d, a))[L[s, d, a][1]]))
line('remaining neurons share', table(lambda s, d, a: 1 - share(C(s, d, a))[list(set(L[s, d, a]))].sum())); line('sharing score', table(lambda s, d, a: schoener(share(C(s, d, a)), share(P(s, d, a)))))
print('\n-- sorted by size on cDC2 cells: rank 1 is the neuron with the largest damage on that donor')
for k in range(8): line(f'rank {k + 1}, MSE increase', table(lambda s, d, a: np.sort(C(s, d, a))[::-1][k]))
print('\nsame neuron leads both populations in', int(sum(L[k][0] == L[k][1] for k in L)), 'of', len(L), 'donor records')
print('cDC2 leader at 5% is also the leader at 0.5% in', int(sum(L[s, d, 'high'][0] == L[s, d, 'low'][0] for s in SEEDS for d in (0, 3, 5))), 'of 15 pairs; precursor leader in', int(sum(L[s, d, 'high'][1] == L[s, d, 'low'][1] for s in SEEDS for d in (0, 3, 5))), 'of 15')
