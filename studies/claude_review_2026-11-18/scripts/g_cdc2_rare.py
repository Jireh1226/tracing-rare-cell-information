"""G, rare-cell link on the proposal's own models (cDC2 study).

Where does the beyond-linear gain sit, and what happens to it for the rare population?
  per cell type   explained sum of squares per cell with each model's own decoder (5 seeds), so the
                  ReLU-minus-PCA gain can be laid against cell-type frequency
  per gene        gain of the ReLU model over PCA, against gene sparsity and cell-type specificity
  rarity          cDC2 cells and the named markers at 5%, 0.5% and reweighted
  readouts        (seed 0, width 8) trained MLP readouts for the cDC2 panel, CLEC10A and CD1C
Original arrays and models are read-only.
"""
import json
import sys

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from common import OUT, STUDY, save
from g_common import decode, pca_code, fit_readouts, r2_test

FITS = STUDY / 'results/main_fits_v1'
CONDS = ['high', 'low', 'weighted']


def main(folds):
    obs = pd.read_csv(STUDY / 'data/raw/hca_observations.csv.gz')
    labels = obs['AuthorCellType'].to_numpy().astype(str)
    for f in folds:
        folder = STUDY / f'data/processed/fold_{f}'
        x = sparse.load_npz(folder / 'expression_log1p.npz').tocsr()
        assert x.shape[0] == len(labels)
        parts = np.load(folder / 'partitions.npz')
        manifest = json.loads((folder / 'manifest.json').read_text())
        symbols = pd.read_csv(folder / 'genes.csv')['gene_symbols'].to_numpy().astype(str)
        named = {s: int(np.flatnonzero(symbols == s)[0]) for s in ['CLEC10A', 'CD1C'] if (symbols == s).any()}
        panel = np.array(manifest['panel_local']['cDC2'])
        te, va, tr = parts['test'], parts['validation'], parts['train']
        xte, xva, xtr = [x[i].toarray().astype(np.float64) for i in (te, va, tr)]
        lte = labels[te]
        types, counts = np.unique(lte, return_counts=True)
        train_freq = {t: float(np.mean(labels[tr] == t)) for t in types}
        gmean = xte.mean(0)
        base = ((xte - gmean) ** 2).sum(1)                      # per-cell SS around the test mean
        sst_gene = ((xte - gmean) ** 2).sum(0)
        det = (xtr > 0).mean(0)
        # cell-type specificity of each gene: largest share of its training expression held by one type
        ltr = labels[tr]
        tsum = np.stack([xtr[ltr == t].sum(0) for t in np.unique(ltr)])
        share = tsum / np.maximum(tsum.sum(0), 1e-12)
        top_type = np.unique(ltr)[share.argmax(0)]
        rows = {'fold': f, 'types': types.tolist(), 'test_counts': counts.tolist(), 'train_freq': [train_freq[t] for t in types],
                'named': named, 'models': [], 'readouts': []}
        store = {}
        for seed in range(5):
            samples = np.load(folder / f'samples_seed_{seed}.npz')
            for width in (8, 128):
                for cond in CONDS:
                    models = []
                    for kind, relu in [('relu', True)] + ([('linear', False)] if width == 8 else []):
                        a = np.load(FITS / f'f{f}_s{seed}_d{width}_{cond}_{kind}/selected.npz')
                        models.append((kind, a['W'].astype(np.float64), a['b'].astype(np.float64), relu))
                    xs = x[samples[cond]].toarray().astype(np.float64)
                    wp, bp = pca_code(xs, width, samples['weights'] if cond == 'weighted' else None)
                    models.append(('pca_clipped', wp, bp, True))
                    for kind, w, b, relu in models:
                        pred = decode(xte, w, b, relu)
                        err = (xte - pred) ** 2
                        cell = base - err.sum(1)                # explained SS per cell
                        gene_r2 = 1 - err.sum(0) / np.maximum(sst_gene, 1e-12)
                        is_c = lte == 'cDC2'
                        rec = {'seed': seed, 'width': width, 'condition': cond, 'model': kind,
                               'explained_per_cell_by_type': [float(cell[lte == t].mean()) for t in types],
                               'explained_per_cell_all': float(cell.mean()),
                               'cdc2_panel_r2': float(np.mean(gene_r2[panel])),
                               'named_r2': {s: float(gene_r2[j]) for s, j in named.items()},
                               'named_within_cdc2_corr': {s: float(np.corrcoef(pred[is_c, j], xte[is_c, j])[0, 1]) if pred[is_c, j].std() > 0 else 0. for s, j in named.items()},
                               'named_mse_in_cdc2': {s: float(err[is_c, j].mean()) for s, j in named.items()}}
                        rows['models'].append(rec)
                        store[(seed, width, cond, kind)] = (gene_r2, w)
                    if seed == 0 and width == 8:
                        for kind, w, b, relu in models:
                            if kind == 'linear':
                                continue
                            feats = np.unique(np.r_[panel, list(named.values())])
                            ro = fit_readouts(xtr @ w.T, xtr[:, feats], xva @ w.T, xva[:, feats], xte @ w.T, xte[:, feats], return_pred=True, epochs=100, patience=8)
                            is_c = lte == 'cDC2'
                            pos = {int(g): i for i, g in enumerate(feats)}
                            rows['readouts'].append({'width': width, 'condition': cond, 'code': kind,
                                'panel_r2_mlp': float(np.mean([ro['nl'][pos[int(g)]] for g in panel])),
                                'panel_r2_lin': float(np.mean([ro['lin'][pos[int(g)]] for g in panel])),
                                'named': {s: {'r2_mlp': float(ro['nl'][pos[j]]), 'r2_lin': float(ro['lin'][pos[j]]),
                                              'within_cdc2_corr_mlp': float(np.corrcoef(ro['pred_nl'][is_c, pos[j]], xte[is_c, j])[0, 1])} for s, j in named.items()}})
                    print('G-cdc2-rare', f, seed, width, cond, flush=True)
        # per-gene gain of the ReLU model over PCA (own decoders), 5% condition, against sparsity and specificity
        gains = {}
        for width in (8, 128):
            g = np.mean([store[(s, width, 'high', 'relu')][0] - store[(s, width, 'high', 'pca_clipped')][0] for s in range(5)], axis=0)
            ok = sst_gene > 0
            order = np.argsort(-np.where(ok, g, -np.inf))[:40]
            rare_types = {t for t, fr in zip(np.unique(ltr), [np.mean(ltr == t) for t in np.unique(ltr)]) if fr < .01}
            gains[str(width)] = {'spearman_gain_vs_detection': float(pd.Series(g[ok]).corr(pd.Series(det[ok]), method='spearman')),
                                 'spearman_gain_vs_specificity': float(pd.Series(g[ok]).corr(pd.Series(share.max(0)[ok]), method='spearman')),
                                 'mean_gain': float(g[ok].mean()), 'genes_gain_above_0.1': int((g[ok] > .1).sum()),
                                 'top_genes': [{'symbol': str(symbols[j]), 'gain': float(g[j]), 'detection': float(det[j]),
                                                'top_type': str(top_type[j]), 'top_share': float(share.max(0)[j])} for j in order],
                                 'gain_genes_top_type_is_rare': int(sum(top_type[j] in rare_types for j in np.flatnonzero(ok & (g > .1)))),
                                 'rare_types': sorted(rare_types)}
        rows['gene_gains'] = gains
        save(OUT / f'G_cdc2_rare_fold{f}.json', rows)
    print('G_CDC2_RARE_DONE', folds, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2])
