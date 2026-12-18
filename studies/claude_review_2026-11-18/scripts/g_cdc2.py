"""G on the proposal's own models: cDC2 study, 2,000 genes, widths 8 and 128, genes as features.

Reads the original study's processed arrays and saved models read-only. For every saved model:
summed held-out R2 over genes (and explained variance) with the model's own decoder, against the
exact linear ceiling for its width. For seed 0: ridge and MLP readouts of all genes from the code.
PCA fitted on the same training sample is the linear reference.
"""
import json
import sys

import numpy as np
import torch
from scipy import sparse

from common import OUT, STUDY, save
from g_common import ceiling_eigs, r2_test, decode, pca_code, fit_readouts, excess, _t

FITS = STUDY / 'results/main_fits_v1'
CONDS = ['high', 'low', 'weighted']


def cov_eigs(x):
    c = _t(x, torch.float64)
    c = c - c.mean(0)
    return torch.linalg.eigvalsh((c.T @ c) / len(c)).flip(0).clamp_min(0).cpu().numpy()


def summarize(pred_te, pred_va, xte, xva, m, ev_corr, ev_cov, panel, prefix=True):
    r2 = r2_test(pred_te, xte)
    order = r2_test(pred_va, xva)
    sst = ((xte - xte.mean(0)) ** 2).sum(0)
    sse = ((xte - pred_te) ** 2).sum(0)
    out = {'S': float(r2.sum()), 'ceiling': float(ev_corr[:m + 1].sum()), 'excess': float(r2.sum() - ev_corr[:m + 1].sum()),
           'explained_variance': float((sst - sse).sum() / len(xte)), 'variance_ceiling': float(ev_cov[:m + 1].sum()),
           'variance_excess': float((sst - sse).sum() / len(xte) - ev_cov[:m + 1].sum()), 'total_variance': float(sst.sum() / len(xte)),
           'mse': float(((xte - pred_te) ** 2).mean()), 'genes_r2_above_half': int((r2 >= .5).sum())}
    if prefix:
        pre = excess(r2, xte, m, order)
        out.update({'prefix_excess': pre.get('prefix_excess'), 'prefix_n': pre.get('prefix_n')})
    else:
        out.update({'prefix_excess': float('nan'), 'prefix_n': None})
    if panel is not None and len(panel) > m + 1:
        out['panel'] = {'S': float(r2[panel].sum()), 'ceiling': float(ceiling_eigs(xte[:, panel])[:m + 1].sum()), 'genes': int(len(panel))}
        out['panel']['excess'] = out['panel']['S'] - out['panel']['ceiling']
    return out


def main(folds):
    for f in folds:
        folder = STUDY / f'data/processed/fold_{f}'
        x = sparse.load_npz(folder / 'expression_log1p.npz').tocsr()
        parts = np.load(folder / 'partitions.npz')
        manifest = json.loads((folder / 'manifest.json').read_text())
        xte_all, xva_all = x[parts['test']].toarray().astype(np.float64), x[parts['validation']].toarray().astype(np.float64)
        keep = (xte_all.var(0) > 0) & (xva_all.var(0) > 0)
        xte, xva = xte_all[:, keep], xva_all[:, keep]
        local = np.cumsum(keep) - 1
        panel = np.array([local[j] for j in manifest['panel_local']['cDC2'] if keep[j]])
        ev_corr, ev_cov = ceiling_eigs(xte), cov_eigs(xte)
        density = float((xte_all > 0).mean())
        active = float(np.median((xte_all > 0).sum(1)))
        xtr = x[parts['train']].toarray().astype(np.float64)
        rows = []
        base = {'fold': f, 'genes': int(keep.sum()), 'test_cells': int(len(xte)), 'density': density, 'median_active_genes': active}
        print('G-cdc2 fold', f, base, flush=True)
        for seed in range(5):
            samples = np.load(folder / f'samples_seed_{seed}.npz')
            for width in (8, 128):
                for cond in CONDS:
                    units = [('relu', True)] + ([('linear', False)] if width == 8 else [])
                    models = []
                    for kind, relu in units:
                        path = FITS / f'f{f}_s{seed}_d{width}_{cond}_{kind}/selected.npz'
                        if path.exists():
                            a = np.load(path)
                            models.append((kind, a['W'].astype(np.float64), a['b'].astype(np.float64), relu))
                    if seed == 0:
                        xs = x[samples[cond]].toarray().astype(np.float64)
                        wts = samples['weights'] if cond == 'weighted' else None
                        wp, bp = pca_code(xs, width, wts)
                        models += [('pca', wp, bp, False), ('pca_clipped', wp, bp, True)]
                    for kind, w, b, relu in models:
                        rec = {**base, 'seed': seed, 'width': width, 'condition': cond, 'model': kind,
                               'own_decoder': summarize(decode(xte_all, w, b, relu)[:, keep], decode(xva_all, w, b, relu)[:, keep],
                                                        xte, xva, width, ev_corr, ev_cov, panel, prefix=seed == 0)}
                        if seed == 0 and cond in ('high', 'low') and kind in ('relu', 'pca'):
                            ro = fit_readouts(xtr @ w.T, xtr[:, keep], xva_all @ w.T, xva, xte_all @ w.T, xte, seed=0)
                            for key in ('lin', 'nl'):
                                e = excess(ro[key], xte, width, ro[key + '_val'])
                                e.pop('prefix_curve', None)
                                e['genes_r2_above_half'] = int((ro[key] >= .5).sum())
                                if len(panel) > width + 1:
                                    e['panel_S'] = float(ro[key][panel].sum())
                                    e['panel_ceiling'] = float(ceiling_eigs(xte[:, panel])[:width + 1].sum())
                                rec['readout_' + key] = e
                        rows.append(rec)
                        o = rec['own_decoder']
                        print('G-cdc2', f, seed, width, cond, kind, 'own: S %.1f ceiling %.1f excess %+.1f | var %.2f ceiling %.2f excess %+.3f | prefix %+.1f' % (
                            o['S'], o['ceiling'], o['excess'], o['explained_variance'], o['variance_ceiling'], o['variance_excess'], o['prefix_excess']) + (
                            ' | readout S lin %.1f mlp %.1f (excess %+.1f, prefix %+.1f)' % (rec['readout_lin']['S'], rec['readout_nl']['S'], rec['readout_nl']['excess'], rec['readout_nl']['prefix_excess'])
                            if 'readout_nl' in rec else ''), flush=True)
                    save(OUT / f'G_cdc2_fold{f}.json', rows)
    print('G_CDC2_DONE', folds, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2])
