"""Applies the rules in PLAN.md for question 3."""
from pathlib import Path
import json, itertools
import numpy as np
from scipy import stats
here = Path(__file__).resolve().parents[1]; d = json.loads((here / 'results' / 'protocols.json').read_text()); fits = d['fits']; arms = ['high', 'low', 'weighted']; seeds = sorted({r['seed'] for r in fits}); n = len(seeds)
R = {(r['donors'], r['genes'], r['start'], r['fold'], r['seed'], r['arm']): r for r in fits}; assert len(R) == 2 * 2 * 2 * 3 * n * 3
F = dict(donors=['five', 'forty'], genes=['variance', 'dispersion'], start=['xavier', 'normal'], stop=['fixed', 'best'], markers=['others', 'precursors'])
words = dict(donors='training and validation donors', genes='input genes', start='starting weights and bias', stop='stopping rule', markers='markers scored')
def get(dn, g, st, sp, mk, key='A'): return np.array([[np.mean([R[dn, g, st, f, s, a][f'{sp}_{mk}'][key] for f in range(3)]) for a in arms] for s in seeds])
def change(c, key='A'): x = get(*c, key); base = x[:, 0].mean(); return 100 * (x[:, 1] - x[:, 0]) / base, 100 * (x[:, 2] - x[:, 1]) / base, x.mean(0)
def ci(v): h = stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return v.mean(), v.mean() - h, v.mean() + h
fmt = lambda t: f'{t[0]:+6.1f}% [{t[1]:+6.1f}, {t[2]:+6.1f}]'
print('inputs: genes shared between the two studies\' lists, by fold', [(r['input'][0] + 1, r['in_study_input']) for r in d['inputs'] if r['input'][1:] == ['five', 'variance']], 'of 2,000')
print(f'\nall 32 combinations, {n} seeds: change in A with rarity (H1 predicts a fall) and with weighting (H2 predicts a rise), as a percentage of A at 5%')
held = {'H1': 0, 'H2': 0}; against = {'H1': 0, 'H2': 0}; C = {}
for c in itertools.product(*F.values()):
    r, w, A = change(c); C[c] = (r, w); a, b = ci(r), ci(w); held['H1'] += a[2] < 0; held['H2'] += b[1] > 0; against['H1'] += a[1] > 0; against['H2'] += b[2] < 0
    tag = ' <- five-seed study' if c == ('five', 'variance', 'xavier', 'fixed', 'others') else ' <- forty-seed study' if c == ('forty', 'dispersion', 'normal', 'best', 'precursors') else ''
    print('  ', ' '.join(f'{v:10s}' for v in c), f'A {A[0]:.4f} {A[1]:.4f} {A[2]:.4f} | rarity {fmt(a)} | weighting {fmt(b)}{tag}')
print(f"\npredicted direction with the interval excluding zero: H1 in {held['H1']} of 32, H2 in {held['H2']} of 32 | opposite direction: H1 in {against['H1']}, H2 in {against['H2']}")
print('H1 AND H2 HOLD REGARDLESS OF SETTINGS:', 'H1', 'YES' if held['H1'] == 32 else 'NO', '| H2', 'YES' if held['H2'] == 32 else 'NO')
print('\neffect of switching one setting from the forty-seed study\'s choice to the five-seed study\'s, averaged over the other settings (percentage points)')
best = {}
for k, (name, lv) in enumerate(F.items()):
    for h, i in [('H1', 0), ('H2', 1)]:
        v = np.mean([C[c][i] for c in C if c[k] == lv[0]], 0) - np.mean([C[c][i] for c in C if c[k] == lv[1]], 0); e = ci(v); best.setdefault(h, []).append((abs(e[0]), name, e)); print(f'   {h} {words[name]:32s}{e[0]:+6.1f} [{e[1]:+6.1f}, {e[2]:+6.1f}]')
for h in best: _, name, e = max(best[h]); ok = e[1] * e[2] > 0; print(f'THE SETTING THAT DECIDES {h}:', words[name].upper() if ok else 'NONE')
base = ('forty', 'dispersion', 'normal', 'best', 'precursors'); both = lambda c: (lambda r, w: f"rarity {fmt(ci(r))} | weighting {fmt(ci(w))} | both as predicted: {'YES' if ci(r)[2] < 0 and ci(w)[1] > 0 else 'no'}")(*C[c]); print('\nthe forty-seed study with one setting switched to the five-seed study\'s choice\n   nothing switched                ', both(base))
for k, (name, lv) in enumerate(F.items()): print(f'   {words[name]:33s}', both(base[:k] + (lv[0],) + base[k + 1:]))
print('average change by input genes:', ' | '.join(f"{w}: rarity {np.mean([C[c][0].mean() for c in C if c[1] == g]):+.1f}%, weighting {np.mean([C[c][1].mean() for c in C if c[1] == g]):+.1f}%" for g, w in [('variance', 'most variable'), ('dispersion', 'highest dispersion')]))
shared = [np.mean([C[c][i] for c in C if c[1] == 'variance' and c[4] == 'precursors'], 0) - np.mean([C[c][i] for c in C if c[1] == 'dispersion' and c[4] == 'precursors'], 0) for i in (0, 1)]; print('effect of input genes on the precursor panel alone, of which 18 to 20 markers are in either input: H1', fmt(ci(shared[0])), '| H2', fmt(ci(shared[1])))
five = C['five', 'variance', 'xavier', 'fixed', 'others']; a, b = ci(five[0]), ci(five[1]); print('\nFIVE-SEED RESULT REPEATS WITH 12 NEW SEEDS:', 'YES' if a[2] < 0 and b[1] > 0 else 'NO', f'| rarity {fmt(a)}, weighting {fmt(b)} | the study reported -8.6% and +5.8%')
print('\ngenes specific to cDC2, by input:', {' '.join(map(str, r['input'])): r['specific'] for r in d['inputs']}); k1 = k2 = 0
for c in itertools.product(*[F[k] for k in ['donors', 'genes', 'start', 'stop']]): r, w, A = change(c + ('specific',)); a, b = ci(r), ci(w); k1 += a[2] < 0; k2 += b[1] > 0; print('  ', ' '.join(f'{v:10s}' for v in c), f'A {A[0]:.4f} {A[1]:.4f} {A[2]:.4f} | rarity {fmt(a)} | weighting {fmt(b)}')
print(f'GENES SPECIFIC TO cDC2 BEHAVE AS H1 AND H2 PREDICT IN ALL 16: H1', 'YES' if k1 == 16 else 'NO', f'({k1})', '| H2', 'YES' if k2 == 16 else 'NO', f'({k2})')
S = [r for r in fits if 'saved_A' in r]; x, y = np.array([r['best_precursors']['A'] for r in S]), np.array([r['saved_A']['precursors'] for r in S]); m = lambda v, a: np.mean([q for q, r in zip(v, S) if r['arm'] == a])
print(f'\ncheck against the study\'s saved networks, same seeds ({len(S)} networks): A', [round(m(x, a), 5) for a in arms], 'saved', [round(m(y, a), 5) for a in arms], '| correlation', round(np.corrcoef(x, y)[0, 1], 4))
