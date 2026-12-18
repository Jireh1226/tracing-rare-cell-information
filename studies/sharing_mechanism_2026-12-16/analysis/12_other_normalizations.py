"""Does the answer depend on dividing by each network's own total? Same per-neuron values, other normalizations. Five seeds, 45 saved hidden-ReLU networks."""
from contextlib import redirect_stdout
from importlib import import_module
import io
from common import *
with redirect_stdout(io.StringIO()): m4 = import_module('4_neuron_contributions')
get, dam = m4.get, m4.dam
def vec(s, d, a, what, who, ref='own_mean'): r = get(s, d, a) if who == 'c' else get(s, d, a, 'Pre-cDC', 'pre'); return np.maximum(dam(r, ref) if what == 'damage' else np.array(r[ref]['own']), 0)
for what in ['damage', 'own effect']:
    print(f'\n================ from {what}'); line('as reported: each network divided by its own total', table(lambda s, d, a: schoener(share(vec(s, d, a, what, 'c')), share(vec(s, d, a, what, 'p')))))
    fixed = lambda s, d, a, who: vec(s, d, a, what, who) / vec(s, d, 'high', what, who).sum()      # the 5% partner's total for the same seed and donor
    sh = lambda s, d, a: np.minimum(fixed(s, d, a, 'c'), fixed(s, d, a, 'p')).sum()
    line('fixed scale (5% partner): amount shared', table(sh)); line('fixed scale (5% partner): amount not shared', table(lambda s, d, a: fixed(s, d, a, 'c').sum() - sh(s, d, a)))
    line('no normalization: sum of the smaller value', table(lambda s, d, a: np.minimum(vec(s, d, a, what, 'c'), vec(s, d, a, what, 'p')).sum()))
    cos = lambda x, y: float(x @ y / np.sqrt((x @ x) * (y @ y))); line('cosine between the two eight-neuron profiles', table(lambda s, d, a: cos(vec(s, d, a, what, 'c'), vec(s, d, a, what, 'p'))))
    line('square roots, so large neurons count less', table(lambda s, d, a: schoener(share(np.sqrt(vec(s, d, a, what, 'c'))), share(np.sqrt(vec(s, d, a, what, 'p'))))))
print('\n================ the replacement value itself moves: each network\'s training mean contains 5% or 0.5% cDC2 cells. Score with that mean minus score with a mean over the same cells in every condition')
def ref(a, r): return pairs(table(lambda s, d, _: schoener(share(vec(s, d, a, 'damage', 'c', r)), share(vec(s, d, a, 'damage', 'p', r)))))[..., 0]
for a, lab in zip(ARMS, ['5%', '0.5%', '0.5% weighted']): v = ref(a, 'own_mean') - ref(a, 'common_cells'); m, lo, hi = interval(v); print(f'{lab:15s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}] up in {int((v > 0).sum())}/15')
w = {r: ref('weighted', r) - ref('high', r) for r in ['own_mean', 'common_cells']}
for r, v in w.items(): m, lo, hi = interval(v); print(f'weighted minus 5%, {r:13s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]')
