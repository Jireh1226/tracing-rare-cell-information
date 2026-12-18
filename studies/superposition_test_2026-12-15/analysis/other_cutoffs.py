"""The same count at other cutoffs, from the per-gene R2 averaged over 40 seeds. Exploratory; the answer uses the authors' cutoff of 0.5."""
from pathlib import Path
import json
import numpy as np
here = Path(__file__).resolve().parents[1]; d = [r for r in json.loads((here / 'results' / 'published_definitions.json').read_text()) if r['model'] == 'gene_means' and r['of'] == 'study']
print('genes recovered (own or linear decoder) and genes recovered only by the ReLU decoder, mean over 3 folds x 3 conditions (lowest of the 9)')
for c in [.2, .3, .4, .5, .6, .7, .8]:
    n = []
    for r in d: o, l, b = [np.nan_to_num(np.array(r[k], float), nan=-1) for k in ('own', 'linear', 'best')]; rec = (o >= c) | (l >= c); n.append((rec.sum(), (rec & (l < c) & (b < c)).sum(), (l >= c).sum()))
    n = np.array(n); print(f'   cutoff {c:.1f}: recovered {n[:, 0].mean():.0f} ({n[:, 0].min()}), linear {n[:, 2].mean():.0f} ({n[:, 2].min()}), only by the ReLU decoder {n[:, 1].mean():.0f} ({n[:, 1].min()})')
