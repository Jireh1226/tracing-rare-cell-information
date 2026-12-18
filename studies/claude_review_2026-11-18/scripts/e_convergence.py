"""E. Are the saved ReLU models at a stationary point, and what does a well-trained one allocate?

Two arms per fold and condition, seed 0, same samples, weights and loss as the study:
  pca_init   ReLU model started from the exact weighted PCA solution (W = V50', b = mu - W'W mu),
             Adam at a constant 3e-4 for 400 epochs;
  continue   the study's saved final ReLU weights, Adam at a constant 1e-3 for 600 epochs.
No plateau scheduler and no early stopping: the point is to watch the marker columns move.
Evaluation uses the fitting sample and the validation donors only. Test donors are not read.
(The pca_init arm was added after analysis A showed that the saved ReLU models overlap the
top-50 principal subspace by 6-37%.)
"""
import sys
import time

import numpy as np
import torch

from common import (OUT, CONDS, GDT, WIDTH, fold, sample, unit, geometry, marker_index, save, meta)

dev = torch.device('cuda')


@torch.no_grad()
def evaluate(w, b, a, wts, v, vd_codes, vt, vt_codes, mk, mu_mk, tmask):
    def pred(x):
        return ((x @ w.T) @ w + b).relu()
    obj = 0.
    for i in range(0, len(a), 2048):
        obj += float((((pred(a[i:i + 2048]) - a[i:i + 2048]) ** 2).mean(1) * wts[i:i + 2048]).sum())
    per = torch.cat([((pred(v[i:i + 2048]) - v[i:i + 2048]) ** 2).mean(1) for i in range(0, len(v), 2048)])
    val = float(torch.stack([per[vd_codes == d].mean() for d in vd_codes.unique()]).mean())
    pm = pred(vt)[:, mk]
    e = (pm - vt[:, mk]) ** 2
    ref = (mu_mk - vt[:, mk]) ** 2
    donor = lambda t: torch.stack([t[vt_codes == d].mean(0) for d in vt_codes.unique()]).mean(0)
    fit = ((pred(a[tmask])[:, mk] - a[tmask][:, mk]) ** 2).mean(0)
    d, lev, nrm, _, _ = geometry(w.double().cpu().numpy())
    return {'training_objective': obj / len(a), 'validation_mse': val,
            'validation_target_marker_mse': donor(e).cpu().tolist(),
            'validation_target_mean_predictor_mse': donor(ref).cpu().tolist(),
            'fitted_target_marker_mse': fit.cpu().tolist(),
            'marker_leverage': lev[mk.cpu().numpy()].tolist(), 'marker_norm': nrm[mk.cpu().numpy()].tolist(),
            'marker_D': d[mk.cpu().numpy()].tolist(), 'median_gene_norm': float(np.median(nrm)),
            'bias_markers': b[mk].cpu().tolist()}


def run_arm(name, w0, b0, lr, epochs, a, wts, ev, seed=0):
    w = torch.nn.Parameter(torch.as_tensor(w0, dtype=torch.float32, device=dev).clone())
    b = torch.nn.Parameter(torch.as_tensor(b0, dtype=torch.float32, device=dev).clone())
    opt = torch.optim.Adam([w, b], lr=lr)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    curve = [{'epoch': 0, **ev(w.detach(), b.detach())}]
    for epoch in range(1, epochs + 1):
        perm = torch.randperm(len(a), device=dev)
        for idx in perm.split(1024):
            opt.zero_grad(set_to_none=True)
            p = ((a[idx] @ w.T) @ w + b).relu()
            loss = (((p - a[idx]) ** 2).mean(1) * wts[idx]).mean()
            loss.backward()
            opt.step()
        if epoch % 50 == 0:
            curve.append({'epoch': epoch, **ev(w.detach(), b.detach())})
    return w.detach().cpu().numpy(), b.detach().cpu().numpy(), curve


def main(folds):
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    (OUT / 'models').mkdir(parents=True, exist_ok=True)
    for f in folds:
        ix, genes, xg, symbols = fold(f)
        mk_np = marker_index(symbols, GDT)
        mk = torch.as_tensor(mk_np, device=dev)
        val = ix['validation']
        v = torch.as_tensor(xg[val].toarray(), device=dev)
        _, vcodes = np.unique(donors[val], return_inverse=True)
        vd = torch.as_tensor(vcodes, device=dev)
        vt_mask = labels[val] == 'gdT'
        vt = v[torch.as_tensor(vt_mask, device=dev)]
        vtc = torch.as_tensor(vcodes[vt_mask], device=dev)
        hi, _ = sample(f, 0, 'high')
        mu_mk = torch.as_tensor(np.asarray(xg[hi].mean(0)).ravel()[mk_np], dtype=torch.float32, device=dev)
        rows = []
        for cond in CONDS:
            idx, wt = sample(f, 0, cond)
            a = torch.as_tensor(xg[idx].toarray(), device=dev)
            wts = torch.as_tensor(wt, dtype=torch.float32, device=dev)
            tmask = torch.as_tensor(labels[idx] == 'gdT', device=dev)
            ev = lambda w, b: evaluate(w, b, a, wts, v, vd, vt, vtc, mk, mu_mk, tmask)
            pca = np.load(OUT / f'pca/fold{f}_s0_{cond}.npz')
            w0 = pca['components'].astype(np.float64)
            mu = pca['mean'].astype(np.float64)
            arms = [('pca_init', w0, mu - w0.T @ (w0 @ mu), 3e-4, 400)]
            st = torch.load(unit(f, 'relu', 0, cond) / 'final.pt', map_location='cpu', weights_only=True)
            arms.append(('continue', st['W'].numpy(), st['b'].numpy(), 1e-3, 600))
            for name, wi, bi, lr, epochs in arms:
                start = time.monotonic()
                w, b, curve = run_arm(name, wi, bi, lr, epochs, a, wts, ev)
                np.savez_compressed(OUT / f'models/fold{f}_{name}_{cond}.npz', W=w, b=b)
                rows.append({'fold': f, 'condition': cond, 'arm': name, 'lr': lr, 'epochs': epochs,
                             'seconds': time.monotonic() - start, 'curve': curve})
                c0, c1 = curve[0], curve[-1]
                print('E', f, cond, name, 'val %.5f -> %.5f | train %.5f -> %.5f | TRDC lev %.4f -> %.4f norm %.3f -> %.3f | val-gdT marker mse %.2f -> %.2f (mean %.2f) | %.0fs' % (
                    c0['validation_mse'], c1['validation_mse'], c0['training_objective'], c1['training_objective'],
                    c0['marker_leverage'][2], c1['marker_leverage'][2], c0['marker_norm'][2], c1['marker_norm'][2],
                    np.mean(c0['validation_target_marker_mse']), np.mean(c1['validation_target_marker_mse']),
                    np.mean(c0['validation_target_mean_predictor_mse']), rows[-1]['seconds']), flush=True)
                save(OUT / f'E_convergence_fold{f}.json', rows)
            del a, wts
            torch.cuda.empty_cache()
        del v, vt
        torch.cuda.empty_cache()
    print('E_DONE', folds, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2, 3])
