"""Does cDC2-specific expression interfere more with the monocyte direction when cDC2 cells are rare? q (distinct part) is orthogonal to the monocyte profile c in gene space, so any cosine between W q and W c is
interference created by compression, in the sense of Elhage et al. 2022 and Definition 1 of Prieto et al. 2026. The second half of that definition, recoverability, is the share of q that lies inside the latent space."""
from importlib import import_module
from common import *
m6 = import_module('6_directions'); grab, row = m6.grab, m6.row
for co, models in [('HCA', ['study', 'relu100', 'linear100', 'pca']), ('GSE194122', ['study', 'linear_output', 'pca'])]:
    for mo in models:
        mono = m6.MONO[co]; t = lambda r: r['test'][mono]
        print(f'\n{co}, {mo}')
        row('interference: cosine between W q and W c', grab(co, mo, lambda r: t(r)['leak'] / np.hypot(t(r)['leak'], t(r)['distinct'])))
        row('length of W q', grab(co, mo, lambda r: np.hypot(t(r)['leak'], t(r)['distinct'])))
        row('recoverability: share of q inside the latent space', grab(co, mo, lambda r: t(r)['kept_distinct']))
        row('share of c inside the latent space', grab(co, mo, lambda r: t(r)['kept_shared']))
