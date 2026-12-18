"""A. Null references, exact PCA optimum and width scan for marker allocation.

For every saved training sample: exact weighted PCA (eigendecomposition of the
weighted centred Gram matrix), marker leverage at widths 5..500, comparison with
the saved linear and ReLU models and with the untrained initialization.
No model is trained. Test and validation cells are not read.
"""
import json
import sys
import time

import numpy as np
import torch

from common import (OUT, RAR, CONDS, GDT, MAIT, WIDTH, fold, sample, state, unit,
                    geometry, init_weights, marker_index, save, meta)

KS = [5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500]
dev = torch.device('cuda')


def pct_rank(values, i):
    return float(np.mean(values <= values[i]))


def exact_pca(a, w, top=500):
    """Top eigenpairs of the weighted centred covariance. a: n x G float64 (GPU)."""
    wn = torch.as_tensor(w / w.sum(), device=dev)
    mu = (wn[:, None] * a).sum(0)
    c = (a - mu) * wn.sqrt()[:, None]
    k = c @ c.T
    ev, u = torch.linalg.eigh(k)
    ev = ev.flip(0)[:top].clamp_min(0)
    u = u.flip(1)[:, :top]
    v = (c.T @ u) / ev.sqrt()                      # G x top, orthonormal columns
    gene_var = (c * c).sum(0)
    total = float(gene_var.sum())
    resid = float(torch.linalg.norm(c.T @ (c @ v[:, :WIDTH]) - v[:, :WIDTH] * ev[:WIDTH]) /
                  torch.linalg.norm(ev[:WIDTH]))
    return mu.cpu().numpy(), v.cpu().numpy(), ev.cpu().numpy(), gene_var.cpu().numpy(), total, resid


def main(folds):
    (OUT / 'pca').mkdir(parents=True, exist_ok=True)
    records = []
    for f in folds:
        ix, genes, xg, symbols = fold(f)
        g = len(genes)
        mk = marker_index(symbols, GDT + MAIT)
        names = GDT + MAIT
        train = ix['training']
        detected = np.asarray((xg[train] > 0).sum(1)).ravel()
        cells = {'fold': f, 'genes': g, 'uniform_leverage': WIDTH / g,
                 'detected_genes_per_training_cell': {
                     'min': int(detected.min()), 'p05': float(np.quantile(detected, .05)),
                     'median': float(np.median(detected)), 'p95': float(np.quantile(detected, .95)),
                     'max': int(detected.max())}}
        print('FOLD', f, json.dumps(cells), flush=True)
        for seed in range(3):
            w0, h0 = init_weights(seed, g)
            saved = json.loads((unit(f, 'relu', seed, 'high') / 'selection.json').read_text())
            init_ok = saved['trials'][0]['initialization_hash'] == h0
            d0, l0, n0, _, _ = geometry(w0)
            for cond in CONDS:
                start = time.monotonic()
                idx, w = sample(f, seed, cond)
                a = torch.as_tensor(xg[idx].toarray(), dtype=torch.float64, device=dev)
                mu, v, ev, gene_var, total, resid = exact_pca(a, w)
                del a
                torch.cuda.empty_cache()
                np.savez_compressed(OUT / f'pca/fold{f}_s{seed}_{cond}.npz',
                                    components=v[:, :WIDTH].T.astype(np.float32), mean=mu.astype(np.float32),
                                    eigenvalues=ev)
                cum = np.cumsum(v ** 2, axis=1)                       # G x top
                lev50 = cum[:, WIDTH - 1]
                rec = {**cells, 'seed': seed, 'condition': cond, 'init_hash_matches': bool(init_ok),
                       'pca_eigen_residual': resid, 'total_variance': total,
                       'eigenvalue_50': float(ev[49]), 'eigenvalue_51': float(ev[50]),
                       'eigenvalue_1': float(ev[0]), 'variance_explained_50': float(ev[:50].sum() / total),
                       'markers': {}}
                models = {}
                for arch in (['relu', 'linear'] if seed == 0 else ['relu']):
                    wm, _ = state(unit(f, arch, seed, cond) / 'selected.pt')
                    models[arch] = wm
                for name, j in zip(names, mk):
                    m = {'weighted_variance': float(gene_var[j]),
                         'variance_rank_fraction': pct_rank(gene_var, j),
                         'variance_over_eigenvalue_50': float(gene_var[j] / ev[49]),
                         'pca_leverage_by_width': {str(k): float(cum[j, k - 1]) for k in KS},
                         'pca50_leverage_rank_fraction': pct_rank(lev50, j),
                         'init': {'D': float(d0[j]), 'leverage': float(l0[j]), 'norm': float(n0[j])}}
                    rec['markers'][name] = m
                for arch, wm in models.items():
                    d, lev, nrm, sv, rank = geometry(wm)
                    q, _ = np.linalg.qr(wm.T)                         # G x 50 orthonormal row-space basis
                    overlap = float(np.sum((q.T @ v[:, :WIDTH]) ** 2) / WIDTH)
                    e = wm @ v[:, :200]                               # code directions of the top 200 PCs
                    en2 = np.sum(e * e, axis=0)
                    gram2 = (e.T @ e) ** 2
                    dpc = np.divide(en2 ** 2, gram2.sum(0), out=np.zeros(200), where=gram2.sum(0) > 0)
                    proj = np.sum((q.T @ v[:, :200]) ** 2, axis=0)    # leverage of each PC direction
                    rec[f'{arch}_model'] = {
                        'rank': rank, 'singular_values_minmax': [float(sv.min()), float(sv.max())],
                        'row_space_overlap_with_pca50': overlap,
                        'sum_D_over_genes': float(d.sum()), 'mean_D_over_genes': float(d.mean()),
                        'sum_leverage_over_genes': float(lev.sum()),
                        'median_gene_norm': float(np.median(nrm)),
                        'pc_basis': {'projection_first50_sum': float(proj[:50].sum()),
                                     'projection_51_200_sum': float(proj[50:].sum()),
                                     'mean_D_first50': float(dpc[:50].mean()), 'mean_D_51_200': float(dpc[50:].mean()),
                                     'sum_D_first200': float(dpc.sum())}}
                    for name, j in zip(names, mk):
                        rec['markers'][name][arch] = {'D': float(d[j]), 'leverage': float(lev[j]), 'norm': float(nrm[j]),
                                                      'leverage_rank_fraction': pct_rank(lev, j)}
                rec['seconds'] = time.monotonic() - start
                records.append(rec)
                save(OUT / f'A_geometry_fold{f}.json', [r for r in records if r['fold'] == f])
                tr = rec['markers']['TRDC']
                print('A', f, seed, cond, 'init_ok', init_ok, 'TRDC pca50 %.5f relu %.5f uniform %.5f resid %.1e %.0fs' % (
                    tr['pca_leverage_by_width']['50'], tr['relu']['leverage'], WIDTH / g, resid, rec['seconds']), flush=True)
    print('A_DONE', folds, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    meta()
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2, 3])
