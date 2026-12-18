"""C. Is marker-specific variation separately retained? diag.py applied to the Hao models.

Evaluation cells: (target) all gamma-delta cells of the test donors, (all) 4,000 random T cells of
the test donors. Centring and permutation are within donor. Training means come from each model's
own fitting sample. Models: the study's selected ReLU and linear models, the matched-step
epoch-800 models, exact PCA with and without output clipping, and the review's trained-out models.
Nothing is trained here. Test donors are used, as in the study's own component analysis.
"""
import sys

import numpy as np

from common import (OUT, MS, CONDS, GDT, fold, sample, state, unit, marker_index, save, meta)
from diag import diagnostics, geometry_of


def main(folds):
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    for f in folds:
        ix, genes, xg, symbols = fold(f)
        mk = marker_index(symbols, GDT)
        test = ix['test']
        rng = np.random.default_rng(20261118 + f)
        sets = {'target': test[labels[test] == 'gdT'], 'all': np.sort(rng.choice(test, 4000, replace=False))}
        dense = {k: xg[v].toarray().astype(np.float64) for k, v in sets.items()}
        codes = {k: np.unique(donors[v], return_inverse=True)[1] for k, v in sets.items()}
        rows = []
        for seed in range(3):
            for cond in CONDS:
                idx, wts = sample(f, seed, cond)
                xs = xg[idx]
                models = [('relu_selected', *state(unit(f, 'relu', seed, cond) / 'selected.pt'), True)]
                if cond != 'high':
                    models.append(('relu_matched800', *state(MS / f'fold{f}/{seed}_{cond}/epoch800.pt'), True))
                if seed == 0:
                    models.append(('linear_selected', *state(unit(f, 'linear', seed, cond) / 'selected.pt'), False))
                    p = np.load(OUT / f'pca/fold{f}_s0_{cond}.npz')
                    w = p['components'].astype(np.float64)
                    mu = p['mean'].astype(np.float64)
                    b = mu - w.T @ (w @ mu)
                    models += [('pca_exact', w, b, False), ('pca_exact_clipped', w, b, True)]
                    for arm in ['pca_init', 'continue']:
                        path = OUT / f'models/fold{f}_{arm}_{cond}.npz'
                        if path.exists():
                            q = np.load(path)
                            models.append((f'relu_{arm}_trained', q['W'].astype(np.float64), q['b'].astype(np.float64), True))
                for name, w, b, relu in models:
                    zs = np.asarray(xs @ w.T)
                    for jj, sym in zip(mk, GDT):
                        wj = w[:, jj]
                        xsj = np.asarray(xs[:, jj].todense()).ravel()
                        cbar = float(np.average(zs @ wj - (wj @ wj) * xsj, weights=wts))
                        own_bar = float(np.average(xsj, weights=wts))
                        geo = geometry_of(w, jj)
                        for key in sets:
                            d = diagnostics(w, b, relu, dense[key], jj, codes[key], cbar, own_bar,
                                            np.random.default_rng(7), n_perm=10)
                            if d is None:
                                continue
                            rows.append({'fold': f, 'seed': seed, 'condition': cond, 'model': name, 'symbol': sym,
                                         'cells': key, 'n': int(len(sets[key])), **geo, **d})
                    print('C', f, seed, cond, name, flush=True)
                save(OUT / f'C_channel_fold{f}.json', rows)
    print('C_DONE', folds, flush=True)


if __name__ == '__main__':
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2, 3])
