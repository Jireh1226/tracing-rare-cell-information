"""Applies the rules in PLAN.md for questions 5, 7, 8 and 9a."""
from pathlib import Path
import json
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1]
b = json.loads((here / 'results' / 'blood.json').read_text())
print('===== 5. same cell, in training or not: share of its profile kept by the encoder')
R = b['memorization']; I = np.array([r['inside'] for r in R]); F = np.array([r['fold'] for r in R])
assert (I.any(1) & ~I.all(1)).sum() == len(R) - I.all(1).sum(); use = ~I.all(1)
for a in ['low', 'weighted']:
    K = np.array([r[a] for r in R]); inn = np.where(I, K, np.nan); outt = np.where(~I, K, np.nan); x, y = np.nanmean(inn, 1)[use], np.nanmean(outt[use], 1); d = x - y; f = F[use]
    print(f"   {'uniform loss' if a == 'low' else 'weighted loss'}: {use.sum()} cells | in training {x.mean():.3f}, not in training {y.mean():.3f} | difference by fold {[round(float(d[f == k].mean()), 3) for k in range(4)]} | higher when in training {100 * (d > 0).mean():.1f}% of cells | smallest difference {d.min():+.3f}")
five = all(d[f == k].mean() >= .10 for k in range(4)) and (d > 0).mean() >= .95
print('   THE ENCODER MEMORIZES ITS RARE TRAINING CELLS UNDER WEIGHTING:', 'YES' if five else 'NO')

print('\n===== 7. blood cells whose rank rose while their margin shrank under weighting')
R = b['margins']; F = np.array([r['fold'] for r in R]); get = lambda a, k: np.array([r[a][k] for r in R]); rank = get('weighted', 'rank').mean(1) - get('low', 'rank').mean(1); m0, m1 = get('low', 'margin'), get('weighted', 'margin'); dm = m1.mean(1) - m0.mean(1)
S = (rank > 1e-12) & (dm < -1e-12); print(f'   cells with a higher rank {(rank > 1e-12).sum()} | of these with a smaller margin {S.sum()} (report: 2,557 and 1,328)')
n0, n1, d0, d1 = get('low', 'top'), get('weighted', 'top'), get('low', 'bottom'), get('weighted', 'bottom'); top = ((n1 - n0) * (1 / d0 + 1 / d1) / 2).mean(1); bottom = ((1 / d1 - 1 / d0) * (n0 + n1) / 2).mean(1); assert np.abs(top + bottom - dm).max() < 1e-9
share = [bottom[S & (F == k)].sum() / dm[S & (F == k)].sum() for k in range(4)]
print(f'   total change in margin {dm[S].sum():.1f}: position along the line between centers {top[S].sum():+.1f}, distance over all dimensions {bottom[S].sum():+.1f}')
print(f'   share of the loss from distance over all dimensions, by fold {np.round(share, 2).tolist()}, overall {bottom[S].sum() / dm[S].sum():.2f} | cells where position itself improved {100 * (top[S] > 0).mean():.1f}%')
rec, rest = [get('weighted', k).mean(1) - get('low', k).mean(1) for k in ['receptor', 'rest']]
print(f'   recorded: margin within the three receptor-gene directions rose for {100 * (rec[S] > 0).mean():.1f}% of these cells; in the other 47 dimensions it fell for {100 * (rest[S] < 0).mean():.1f}%; both {100 * ((rec > 0) & (rest < 0))[S].mean():.1f}%')
G = (rank > 1e-12) & ~S; print(f'   recorded, cells whose rank and margin both rose ({G.sum()}): position {top[G].sum():+.1f}, distance {bottom[G].sum():+.1f}')
print('   THE MARGIN SHRANK BECAUSE IT COUNTS EVERY DIMENSION:', 'YES' if min(share) > .5 else 'NO')

print('\n===== 8. 140 or 500 Vd2+ training cells, same loss share')
R = b['examples']; P = [r for r in R if r['donor'] is None]; D = [r for r in R if r['donor']]; tot = lambda q, s: sum(q(r) for r in P if r['draw'] == s)
print('   at the validation cutoff, by draw: missed 140', [tot(lambda r: r['missed']['140'], s) for s in range(3)], '500', [tot(lambda r: r['missed']['500'], s) for s in range(3)], '| false-positive rate 140', [round(100 * tot(lambda r: r['false_positives']['140'], s) / tot(lambda r: r['others'], s), 2) for s in range(3)], '500', [round(100 * tot(lambda r: r['false_positives']['500'], s) / tot(lambda r: r['others'], s), 2) for s in range(3)])
ok = []; donors = sorted({r['donor'] for r in D}); wins = {}
for k in ['140', '500']:
    x, y = [[tot(lambda r: r['missed_matched'][k][n], s) for s in range(3)] for n in ['140', '500']]; ok.append(all(v < u for u, v in zip(x, y)))
    per = {v: [np.mean([r['missed_matched'][k][n] for r in D if r['donor'] == v]) for n in ['140', '500']] for v in donors}; wins[k] = sum(q[1] < q[0] for q in per.values()); fp = [tot(lambda r: r['false_positives'][k], s) for s in range(3)]
    print(f'   both models at the {k}-cell model\'s false-positive count {fp}: missed 140 {x}, 500 {y} | fewer with 500 in {wins[k]} of 8 donors | by donor (140, 500) {[(round(q[0], 1), round(q[1], 1)) for q in per.values()]}')
for r_ in ['0.005', '0.01', '0.02', '0.05']: print(f'   recorded, exactly {100 * float(r_):.1f}% false positives in each fold: missed 140 {np.mean([tot(lambda r: r["missed_at_rate"][r_]["140"], s) for s in range(3)]):.0f}, 500 {np.mean([tot(lambda r: r["missed_at_rate"][r_]["500"], s) for s in range(3)]):.0f} of {tot(lambda r: r["cells"], 0)}')
print('   MORE EXAMPLES REDUCE MISSES AT THE SAME FALSE-POSITIVE RATE:', 'YES' if all(ok) and min(wins.values()) >= 7 else 'NO')

print('\n===== 9a. gene programs calibrated on training donors only, 35 seeds')
T = json.loads((here / 'results' / 'training_only.json').read_text()); info = {r['fold']: r for r in T if 'top' in r}; dc = {0: 16, 1: 12, 2: 2};  # the program on which cDC2 training cells score highest, see CHANGES.md
J = {(r['fold'], r['seed'], r['arm']): r for r in T if 'arm' in r}; seeds = range(10005, 10040); arms = ['high', 'low', 'weighted']
A = lambda key, q: np.array([[[q(np.array(J[f, s, a][key]), f) for a in arms] for s in seeds] for f in range(3)])
print('   dendritic program found from training cells in folds', dc, '| largest correlation between programs in test cells', [round(info[f]['largest_test_correlation'], 2) for f in info])
for tag, l, d in [('r2, as in the report', 'linear', 'decoder'), ('strict R2 on new donors', 'linear_outside', 'decoder_outside')]:
    L, E = A(l, lambda v, f: v[dc[f]]).mean(0), A(d, lambda v, f: v[dc[f]]).mean(0); g = (E - L)[:, 1] - (E - L)[:, 0]; h = stats.t.ppf(.975, 34) * g.std(ddof=1) / 35 ** .5
    only = np.array([[[((np.array(J[f, s, a][d]) >= .5) & (np.array(J[f, s, a][l]) < .5)).sum() for a in arms] for s in seeds] for f in range(3)]); cnt = lambda k: np.array([[[(np.array(J[f, s, a][k]) >= .5).sum() for a in arms] for s in seeds] for f in range(3)]).mean((0, 1))
    c = [(L[:, 1] < L[:, 0]).sum(), (L[:, 2] > L[:, 1]).sum(), bool((E.mean(0) > L.mean(0)).all()), g.mean() - h > 0, only.mean((1, 2)).min()]
    print(f'   {tag}: dendritic program, linear {np.round(L.mean(0), 3).tolist()}, decoder {np.round(E.mean(0), 3).tolist()} | linear fell with rarity in {c[0]} of 35 seeds, rose with weighting in {c[1]} | decoder advantage grew by {g.mean():+.3f} [{g.mean() - h:+.3f}, {g.mean() + h:+.3f}]')
    print(f'      programs at least half recovered: linear {np.round(cnt(l), 1).tolist()}, decoder {np.round(cnt(d), 1).tolist()}, only after decoding {np.round(only.mean((0, 1)), 1).tolist()} (by fold {np.round(only.mean((1, 2)), 1).tolist()})')
    print('      THE PROGRAM RESULTS HOLD:', 'YES' if c[0] >= 33 and c[2] and c[3] and c[4] >= 10 else 'NO')
