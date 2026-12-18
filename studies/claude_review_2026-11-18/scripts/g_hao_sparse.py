"""H. Hao T cells in the proposal's input regime: 2,000 variable genes, counts per 10,000, widths 8 and 50.
See the addendum in PROTOCOL_G.md. The tied ReLU model is trained with the original study's locked
settings; exact PCA is the linear reference. Everything is written under this review's folder."""
import sys
import time

import numpy as np
import torch

from common import (OUT, CONDS, GDT, MAIT, fold, sample, marker_index, save, meta)
from d_readouts import logistic, scores
from g_common import ceiling_eigs, r2_test, decode, pca_code, fit_readouts, excess, _t, dev

WIDTHS = (8, 50)


def select_genes(xtr, forced, n=2000):
    """Binned normalized dispersion on linear counts per 10,000 (fitting cells only)."""
    lin = xtr.copy()
    lin.data = np.expm1(lin.data)
    mean = np.asarray(lin.mean(0)).ravel()
    var = np.asarray(lin.multiply(lin).mean(0)).ravel() - mean ** 2
    det = np.asarray((xtr > 0).sum(0)).ravel()
    ok = (det >= 3) & (mean > 0)
    logdisp = np.where(ok, np.log(np.maximum(var, 1e-12) / np.maximum(mean, 1e-12)), -np.inf)
    bins = np.digitize(np.log1p(mean), np.quantile(np.log1p(mean[ok]), np.linspace(0, 1, 21)[1:-1]))
    z = np.full(len(mean), -np.inf)
    for b in np.unique(bins[ok]):
        m = ok & (bins == b)
        sd = logdisp[m].std()
        z[m] = (logdisp[m] - logdisp[m].mean()) / (sd if sd > 0 else 1)
    z[forced] = np.inf
    return np.sort(np.argsort(-z)[:n])


def fit_original(x, v, vd, width, seed, weights=None, epochs=400, lr=1e-3, batch=512):
    """The original study's fitter: random start, Adam, checkpoint at the lowest unweighted validation error."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    g = x.shape[1]
    w = torch.nn.Parameter(torch.empty(width, g, device=dev))
    torch.nn.init.normal_(w, mean=0., std=g ** -.5)
    b = torch.nn.Parameter(torch.zeros(g, device=dev))
    opt = torch.optim.Adam([w, b], lr=lr)
    rng = np.random.default_rng(seed + 70000)
    wt = None if weights is None else _t(weights)
    best, best_epoch, state = float('inf'), -1, None
    for epoch in range(epochs + 1):
        if epoch:
            order = rng.permutation(len(x))
            for s in range(0, len(x), batch):
                idx = torch.as_tensor(order[s:s + batch], device=dev)
                per = ((((x[idx] @ w.T) @ w + b).relu() - x[idx]) ** 2).mean(1)
                loss = per.mean() if wt is None else (per * wt[idx]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with torch.no_grad():
            val = float(((((v @ w.T) @ w + b).relu() - v) ** 2).mean())
        if val < best:
            best, best_epoch = val, epoch
            state = (w.detach().cpu().numpy().astype(np.float64), b.detach().cpu().numpy().astype(np.float64))
    return state[0], state[1], best_epoch, best


def main(folds):
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    for f in folds:
        start = time.monotonic()
        ix, genes, xg, symbols = fold(f)
        x10 = xg.copy()
        x10.data = np.log1p(np.expm1(x10.data) / 100.)          # counts per 10,000, log1p
        tr, va, te = ix['training'], ix['validation'], ix['test']
        forced = marker_index(symbols, GDT + MAIT)
        sel = select_genes(x10[tr], forced)
        local = {int(g): i for i, g in enumerate(sel)}
        trdc = local[int(marker_index(symbols, ['TRDC'])[0])]
        X = {k: x10[v][:, sel].toarray().astype(np.float64) for k, v in [('t', tr), ('v', va), ('s', te)]}
        keep = (X['s'].var(0) > 0) & (X['v'].var(0) > 0) & (X['t'].var(0) > 0)
        xs_c = _t(X['s'][:, keep], torch.float64)
        xs_c = xs_c - xs_c.mean(0)
        ev_cov = torch.linalg.eigvalsh((xs_c.T @ xs_c) / len(xs_c)).flip(0).clamp_min(0).cpu().numpy()
        tv = float(ev_cov.sum())
        del xs_c
        y, yv, ys = [(labels[v] == 'gdT').astype(int) for v in (tr, va, te)]
        is_g = labels[te] == 'gdT'
        base = {'fold': f, 'genes': int(len(sel)), 'genes_kept': int(keep.sum()), 'density': float((X['s'] > 0).mean()),
                'median_active_genes': float(np.median((X['s'] > 0).sum(1))), 'total_variance': tv, 'trdc_selected_without_forcing': None}
        print('H fold', f, base, flush=True)
        vt = _t(X['v'])
        rows = []
        gmean = X['s'].mean(0)
        base_cell = ((X['s'] - gmean) ** 2)[:, keep].sum(1)
        for cond in CONDS:
            idx, wts = (lambda r: (r[0], r[1]))(sample(f, 0, cond))
            xs = x10[idx][:, sel].toarray().astype(np.float64)
            xt = _t(xs)
            for width in WIDTHS:
                wp, bp = pca_code(xs, width, wts if cond == 'weighted' else None)
                models = [('pca', 0, wp, bp, True, None)]
                for seed in range(3):
                    w, b, ep, val = fit_original(xt, vt, None, width, seed, wts if cond == 'weighted' else None)
                    models.append(('relu', seed, w, b, True, ep))
                for name, seed, w, b, relu, ep in models:
                    pred = decode(X['s'], w, b, relu)
                    err = (X['s'] - pred) ** 2
                    explained = float(tv - err[:, keep].sum() / len(pred))
                    cell = base_cell - err[:, keep].sum(1)
                    z = {k: X[k] @ w.T for k in 'tvs'}
                    mu, sd = z['t'].mean(0), z['t'].std(0)
                    zz = [((z[k] - mu) / np.where(sd > 0, sd, 1)).astype(np.float32) for k in 'tvs']
                    p, info = logistic(zz[0], y, zz[1], yv, donors[va], zz[2])
                    ap = scores(ys, p, donors[te])
                    rec = {**base, 'condition': cond, 'width': width, 'model': name, 'seed': seed, 'selected_epoch': ep,
                           'explained_variance': explained, 'variance_ceiling': float(ev_cov[:width + 1].sum()),
                           'variance_excess': explained - float(ev_cov[:width + 1].sum()),
                           'explained_per_cell_gdt': float(cell[is_g].mean()), 'explained_per_cell_other': float(cell[~is_g].mean()),
                           'ap': float(np.mean([v['AP'] for v in ap.values()])), 'ap_by_donor': {k: v['AP'] for k, v in ap.items()},
                           'trdc_norm': float(np.linalg.norm(w[:, trdc])),
                           'trdc_r2_own_decoder': float(r2_test(pred[:, [trdc]], X['s'][:, [trdc]])[0])}
                    if seed == 0:
                        ro = fit_readouts(z['t'], X['t'][:, keep], z['v'], X['v'][:, keep], z['s'], X['s'][:, keep], epochs=100, patience=8)
                        e = excess(ro['nl'], X['s'][:, keep], width, ro['nl_val'])
                        e.pop('prefix_curve', None)
                        rec['readout_mlp'] = e
                        rec['readout_lin_S'] = float(ro['lin'].sum())
                        kpos = int(np.cumsum(keep)[trdc] - 1)
                        rec['trdc_r2_mlp'], rec['trdc_r2_lin'] = float(ro['nl'][kpos]), float(ro['lin'][kpos])
                        zm = {k: z[k] - np.outer(X[k][:, trdc], w[:, trdc]) for k in 'tvs'}
                        r1 = fit_readouts(zm['t'], X['t'][:, [trdc]], zm['v'], X['v'][:, [trdc]], zm['s'], X['s'][:, [trdc]], epochs=80, patience=8)
                        rec['trdc_r2_mlp_without_own'] = float(r1['nl'][0])
                    rows.append(rec)
                    print('H', f, cond, width, name, seed, 'var %.2f ceiling %.2f excess %+.3f | AP %.3f | TRDC norm %.2f own-dec R2 %.3f' % (
                        rec['explained_variance'], rec['variance_ceiling'], rec['variance_excess'], rec['ap'], rec['trdc_norm'], rec['trdc_r2_own_decoder']) + (
                        ' | readout S mlp %.1f (ceiling %.1f, excess %+.1f, prefix %+.1f) TRDC mlp %.3f without own %.3f' % (
                            rec['readout_mlp']['S'], rec['readout_mlp']['ceiling'], rec['readout_mlp']['excess'], rec['readout_mlp']['prefix_excess'],
                            rec['trdc_r2_mlp'], rec['trdc_r2_mlp_without_own']) if seed == 0 else '') + ' | %.0fs' % (time.monotonic() - start), flush=True)
                    save(OUT / f'H_hao_sparse_fold{f}.json', rows)
            del xt
        del vt
        torch.cuda.empty_cache()
    print('H_DONE', folds, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2, 3])
