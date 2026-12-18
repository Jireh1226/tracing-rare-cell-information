"""B2. (Adds mean-replaced context and whole-cell error to B; added after fold 0 of B showed
that zeroing the context is confounded with the decoder bias.)

Own-input and other-gene contributions on fitted, unseen, validation and test cells.

Same algebra as the study's component removal, applied to four groups of gamma-delta
cells so that memorization, donor shift and interference can be told apart.
Saved models only; nothing is trained.
"""
import sys

import numpy as np

from common import (OUT, MS, CONDS, GDT, fold, sample, state, unit, marker_index, save, meta)


def decompose(x, w, b, mk, relu, cbar):
    """Per-cell squared errors for the markers under several component replacements.

    cbar is the weighted training-sample mean of the other-gene (context) term. Replacing the
    context by cbar keeps the decoder threshold where training put it, unlike setting it to zero.
    """
    wm = w[:, mk]
    norm2 = np.sum(wm * wm, axis=0)
    actual = x[:, mk]
    z = x @ w.T
    pre = z @ wm + b[mk]
    own = actual * norm2
    t = (lambda a: np.maximum(a, 0)) if relu else (lambda a: a)
    full = t(z @ w + b)
    err = {'mse': (t(pre) - actual) ** 2, 'own_only_mse': (t(own + b[mk]) - actual) ** 2,
           'no_own_mse': (t(pre - own) - actual) ** 2,
           'mean_context_mse': (t(own + b[mk] + cbar) - actual) ** 2,
           'cell_mse_all_genes': np.repeat(((full - x) ** 2).mean(1)[:, None], len(mk), axis=1)}
    return err, actual


def context_mean(xs, weights, w, b, mk):
    """Weighted mean of the other-gene contribution to each marker over the model's fitting sample."""
    wm = w[:, mk]
    c = np.asarray(xs @ w.T) @ wm - np.asarray(xs[:, mk].todense()) * np.sum(wm * wm, axis=0)
    return np.average(c, axis=0, weights=weights)


def summarize(err, actual, mu, donors):
    out = {}
    for key, e in err.items():
        out[key] = [float(np.mean([e[donors == d, j].mean() for d in np.unique(donors)])) for j in range(e.shape[1])]
        out[key + '_pooled'] = e.mean(0).tolist()
    m = (actual - mu) ** 2
    out['mean_mse'] = [float(np.mean([m[donors == d, j].mean() for d in np.unique(donors)])) for j in range(m.shape[1])]
    out['n'] = int(len(actual))
    out['donors'] = int(len(np.unique(donors)))
    return out


def main(folds):
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    rng = np.random.default_rng(20261118)
    for f in folds:
        ix, genes, xg, symbols = fold(f)
        mk = marker_index(symbols, GDT)
        train, val, test = ix['training'], ix['validation'], ix['test']
        tg = train[labels[train] == 'gdT']
        groups_fixed = {'validation_target': val[labels[val] == 'gdT'], 'test_target': test[labels[test] == 'gdT']}
        other_test = test[labels[test] != 'gdT']
        groups_fixed['test_other'] = np.sort(rng.choice(other_test, 3000, replace=False))
        dense = {k: xg[v].toarray().astype(np.float64) for k, v in groups_fixed.items()}
        dense_tg = xg[tg].toarray().astype(np.float64)
        rows = []
        for seed in range(3):
            hi, _ = sample(f, seed, 'high')
            mu = np.asarray(xg[hi].mean(0)).ravel()[mk]
            models = []
            for cond in CONDS:
                for arch in (['relu', 'linear'] if seed == 0 else ['relu']):
                    models.append((arch, cond, 'selected', unit(f, arch, seed, cond) / 'selected.pt'))
            for cond in ['low', 'weighted']:
                for epoch in [100, 400, 800]:
                    models.append(('relu', cond, f'matched{epoch}', MS / f'fold{f}/{seed}_{cond}/epoch{epoch}.pt'))
            for arch, cond, kind, path in models:
                w, b = state(path)
                idx, wts = sample(f, seed, cond)
                cbar = context_mean(xg[idx], wts, w, b, mk)
                fitted = np.isin(tg, idx)
                so = idx[labels[idx] != 'gdT']
                so = np.sort(rng.choice(so, 3000, replace=False))
                parts = {'fitted_target': (dense_tg[fitted], donors[tg][fitted]),
                         'unseen_fitting_donor_target': (dense_tg[~fitted], donors[tg][~fitted]),
                         'fitted_other': (xg[so].toarray().astype(np.float64), donors[so])}
                for k, v in groups_fixed.items():
                    parts[k] = (dense[k], donors[v])
                for group, (x, dn) in parts.items():
                    err, actual = decompose(x, w, b, mk, arch == 'relu', cbar)
                    s = summarize(err, actual, mu, dn)
                    for j, name in enumerate(GDT):
                        rows.append({'fold': f, 'seed': seed, 'architecture': arch, 'condition': cond, 'kind': kind,
                                     'group': group, 'symbol': name, 'n': s['n'], 'donors': s['donors'],
                                     'mse': s['mse'][j], 'own_only_mse': s['own_only_mse'][j],
                                     'no_own_mse': s['no_own_mse'][j], 'mean_mse': s['mean_mse'][j],
                                     'mean_context_mse': s['mean_context_mse'][j], 'cell_mse_all_genes': s['cell_mse_all_genes'][j],
                                     'context_mean': float(cbar[j]), 'bias': float(b[mk][j]), 'norm2': float(np.sum(w[:, mk[j]] ** 2)),
                                     'mse_pooled': s['mse_pooled'][j], 'own_only_mse_pooled': s['own_only_mse_pooled'][j],
                                     'no_own_mse_pooled': s['no_own_mse_pooled'][j]})
                print('B2', f, seed, arch, cond, kind, flush=True)
            save(OUT / f'B2_components_fold{f}.json', rows)
    print('B2_DONE', folds, flush=True)


if __name__ == '__main__':
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2, 3])
