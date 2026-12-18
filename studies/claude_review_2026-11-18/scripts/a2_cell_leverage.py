"""A2. How much of the exact 50-dimensional linear optimum is spent on individual fitted cells.

Cell leverage h_c = sum over the top 50 left singular vectors of U_ck^2 for the weighted centred
sample. It sums to 50 over the 10,000 cells. A cell with leverage near 1 has a direction to itself.
Training samples only.
"""
import sys

import numpy as np
import torch

from common import OUT, CONDS, WIDTH, fold, sample, save, meta

dev = torch.device('cuda')


def main(folds):
    labels = meta()['celltype.l2']
    rows = []
    for f in folds:
        ix, genes, xg, symbols = fold(f)
        for seed in range(3):
            for cond in CONDS:
                idx, w = sample(f, seed, cond)
                a = torch.as_tensor(xg[idx].toarray(), dtype=torch.float64, device=dev)
                wn = torch.as_tensor(w / w.sum(), device=dev)
                c = (a - (wn[:, None] * a).sum(0)) * wn.sqrt()[:, None]
                ev, u = torch.linalg.eigh(c @ c.T)
                u = u.flip(1)[:, :WIDTH]
                h = (u * u).sum(1).cpu().numpy()
                energy = (c * c).sum(1).cpu().numpy()
                del a, c, u
                torch.cuda.empty_cache()
                t = labels[idx] == 'gdT'
                rows.append({'fold': f, 'seed': seed, 'condition': cond, 'target_cells': int(t.sum()),
                             'target_leverage_sum': float(h[t].sum()), 'target_leverage_mean': float(h[t].mean()),
                             'target_leverage_min': float(h[t].min()), 'target_leverage_median': float(np.median(h[t])),
                             'other_leverage_mean': float(h[~t].mean()), 'other_leverage_max': float(h[~t].max()),
                             'uniform_cell_leverage': WIDTH / len(idx),
                             'target_share_of_weighted_variance': float(energy[t].sum() / energy.sum()),
                             'eigenvalue_50': float(ev.flip(0)[49]), 'eigenvalue_51': float(ev.flip(0)[50]),
                             'single_target_cell_weighted_energy_median': float(np.median(energy[t]))})
                print('A2', rows[-1], flush=True)
                save(OUT / 'A2_cell_leverage.json', rows)
    print('A2_DONE', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2, 3])
