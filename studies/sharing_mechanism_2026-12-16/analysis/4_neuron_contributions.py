"""Three references, own effect versus coupling, and signed contributions that do not depend on reconstruction error. Saved networks only."""
from common import *
from scipy.optimize import linear_sum_assignment
J = load(HERE / 'results/a_neurons.json'); N = ['HCA_BM_BM3', 'HCA_BM_BM7', 'HCA_BM_BM8', 'HCA_BM_BM1', 'HCA_BM_BM6', 'HCA_BM_BM2', 'HCA_BM_BM4', 'HCA_BM_BM5']; L = leaders(); old = observed()
R = {(r['seed'], N.index(r['donor']), r['arm'], r['epoch'], r['cells'], r['genes']): r for r in J['rows']}
get = lambda s, d, a, c='cDC2', g='cDC2', ep=100: R[s, d, a, ep, c, g]; dam = lambda r, k='own_mean': np.array(r[k]['own']) + np.array(r[k]['coupling'])
print('agrees with the archive to', max(np.abs(dam(get(*k)) - old[k]['target']['mean']).max() for k in old), max(np.abs(dam(get(*k), 'zero') - old[k]['target']['zero']).max() for k in old), '\n')
parts = [('leader', lambda k: [L[k][0]]), ('precursor leader', lambda k: [L[k][1]]), ('other neurons', lambda k: [u for u in range(8) if u not in L[k]]), ('all eight', lambda k: list(range(8)))]
for ref in ['own_mean', 'common_cells', 'zero']:
    print(f'================ reference activation: {ref}')
    for nm, sel in parts:
        line(f'{nm}: damage', table(lambda s, d, a: dam(get(s, d, a), ref)[sel((s, d, a))].sum())); line(f'{nm}: own effect', table(lambda s, d, a: np.array(get(s, d, a)[ref]['own'])[sel((s, d, a))].sum())); line(f'{nm}: coupling', table(lambda s, d, a: np.array(get(s, d, a)[ref]['coupling'])[sel((s, d, a))].sum()))
    line('score from damage', table(lambda s, d, a: schoener(share(dam(get(s, d, a), ref)), share(dam(get(s, d, a, 'Pre-cDC', 'pre'), ref))))); line('score from own effect', table(lambda s, d, a: schoener(share(get(s, d, a)[ref]['own']), share(get(s, d, a, 'Pre-cDC', 'pre')[ref]['own']))))
print('\n================ signed contributions to the true cDC2 marker elevation (1 = the whole elevation; additive over neurons before the output ReLU)')
for ref in ['own_mean', 'common_cells', 'zero']:
    print('-- reference', ref); line('reproduced elevation after the ReLU', table(lambda s, d, a: get(s, d, a)['gain'])); line('  from the reference output', table(lambda s, d, a: get(s, d, a)[ref]['base'])); line('  from the output ReLU', table(lambda s, d, a: get(s, d, a)['relu_part']))
    for nm, sel in parts: line(f'  from {nm}', table(lambda s, d, a: np.array(get(s, d, a)[ref]['signed'])[sel((s, d, a))].sum()))
    print('   split by how much the same neuron matters to precursors (smaller of its two shares, as in the score)')
    def split(s, d, a, want):
        c = np.array(get(s, d, a)[ref]['signed']); p = share(c); q = share(get(s, d, a, 'Pre-cDC', 'pre')[ref]['signed']); m = np.minimum(p, q) * np.maximum(c, 0).sum(); return m.sum() if want == 'shared' else np.maximum(c, 0).sum() - m.sum()
    line('  shared with precursors', table(lambda s, d, a: split(s, d, a, 'shared'))); line('  not shared', table(lambda s, d, a: split(s, d, a, 'distinct'))); line('  shared fraction (score from signed contributions)', table(lambda s, d, a: split(s, d, a, 'shared') / (split(s, d, a, 'shared') + split(s, d, a, 'distinct'))))
print('\n================ CD14 monocytes on the same cDC2 markers'); line('reproduced elevation', table(lambda s, d, a: get(s, d, a, 'CD14 Mono')['gain'])); line('signed error', table(lambda s, d, a: get(s, d, a, 'CD14 Mono')['signed_error']))
line('score, cDC2 against monocytes, damage', table(lambda s, d, a: schoener(share(dam(get(s, d, a))), share(dam(get(s, d, a, 'CD14 Mono')))))); line('score, cDC2 against monocytes, own effect', table(lambda s, d, a: schoener(share(get(s, d, a)['own_mean']['own']), share(get(s, d, a, 'CD14 Mono')['own_mean']['own']))))
M = [np.array(m[k]) for m in J['match'] for k in ('high_low', 'low_weighted')]; same = [np.mean(linear_sum_assignment(-m)[1] == np.arange(8)) for m in M]; print('\nSame-index neurons across conditions are the best one-to-one match by activation correlation in', f'{np.mean(same):.0%} of neurons; mean correlation of same-index neurons {np.mean([np.diag(m).mean() for m in M]):.2f}')
