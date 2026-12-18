"""F. Low against weighted in a 28,000-cell sample (140 target cells). See PROTOCOL_F.md.

Usage: f_weighted_large.py pca FOLD...     exact weighted PCA, cell leverage, errors, AP
       f_weighted_large.py relu FOLD...    ReLU model started from that PCA (run only if stage 1 allows)
"""
import sys
import time

import numpy as np
import torch

from common import (OUT, DATA, GDT, WIDTH, fold, marker_index, save, meta, _cache)
from d_readouts import logistic, scores

dev = torch.device('cuda')
N, NT, SEED = 28000, 140, 0


def quotas(capacity, n):
    capacity = np.asarray(capacity, int)
    assert 0 <= n <= capacity.sum()
    ideal = capacity * n / capacity.sum()
    q = np.floor(ideal).astype(int)
    for j in np.argsort(-(ideal - q), kind='stable')[:n - int(q.sum())]:
        q[j] += 1
    assert q.sum() == n and np.all(q <= capacity)
    return q


def draw(rows, strata, n, rng):
    keys, counts = np.unique(strata[rows], return_counts=True)
    out = []
    for key, k in zip(keys, quotas(counts, n)):
        out.extend(rng.permutation(rows[strata[rows] == key])[:k])
    return np.asarray(out, int)


def make_sample(f, labels, donors):
    sp = np.load(DATA / f'readouts_fold{f}/split_seed0.npz')
    rep = np.array([_cache['ci'][c] for c in sp['representation_cells']])
    rng = np.random.default_rng(27000 + SEED)
    tgt = draw(rep[labels[rep] == 'gdT'], donors, NT, rng)
    strata = np.char.add(np.char.add(donors.astype(str), '|'), labels.astype(str))
    oth = draw(rep[labels[rep] != 'gdT'], strata, N - NT, rng)
    idx = np.sort(np.r_[tgt, oth])
    assert len(set(idx)) == N
    return idx


def weights_for(labels_idx, cond):
    w = np.ones(len(labels_idx))
    if cond == 'weighted':
        p = float(np.mean(labels_idx == 'gdT'))
        w[labels_idx == 'gdT'] = .05 * (1 - p) / (p * .95)
        w /= w.mean()
        assert np.isclose(w[labels_idx == 'gdT'].sum() / w.sum(), .05)
    return w


def exact_pca(xs, w):
    a = torch.as_tensor(xs.toarray(), dtype=torch.float64, device=dev)
    wn = torch.as_tensor(w / w.sum(), device=dev)
    mu = (wn[:, None] * a).sum(0)
    a.sub_(mu).mul_(wn.sqrt()[:, None])
    cov = a.T @ a
    ev, v = torch.linalg.eigh(cov)
    del cov
    ev, v = ev.flip(0)[:200].clamp_min(0), v.flip(1)[:, :WIDTH].contiguous()
    z = a @ v
    h = (z * z / ev[:WIDTH]).sum(1)
    energy = (a * a).sum(1)
    resid = float(torch.linalg.norm(a.T @ z - v * ev[:WIDTH]) / torch.linalg.norm(ev[:WIDTH]))
    out = (mu.cpu().numpy(), v.T.cpu().numpy(), ev.cpu().numpy(), h.cpu().numpy(), energy.cpu().numpy(), resid)
    del a, v, z
    torch.cuda.empty_cache()
    return out


def errors(w, b, relu, groups, dense, donors_of, mk, mu_mk):
    out = {}
    for g, x in dense.items():
        pred = (x @ w.T) @ w + b
        if relu:
            pred = np.maximum(pred, 0)
        d = donors_of[g]
        dm = lambda e: float(np.mean([e[d == k].mean() for k in np.unique(d)]))
        out[g] = {'n': int(len(x)), 'marker_mse': dm(((pred[:, mk] - x[:, mk]) ** 2).mean(1)),
                  'marker_mean_predictor_mse': dm(((mu_mk - x[:, mk]) ** 2).mean(1)),
                  'trdc_mse': dm((pred[:, mk[2]] - x[:, mk[2]]) ** 2),
                  'cell_mse_all_genes': dm(((pred - x) ** 2).mean(1))}
    return out


def readout(w, xt, f, labels, donors, ix):
    wt = torch.as_tensor(w, dtype=torch.float32, device=dev)
    z = {k: (v @ wt.T).cpu().numpy().astype(np.float64) for k, v in xt.items()}
    mu, sd = z['t'].mean(0), z['t'].std(0)
    zt, zv, zs = [((z[k] - mu) / sd).astype(np.float32) for k in 'tvs']
    y, yv, ys = [(labels[ix[k]] == 'gdT').astype(int) for k in ('training', 'validation', 'test')]
    p, info = logistic(zt, y, zv, yv, donors[ix['validation']], zs)
    return {'selection': info, 'test': scores(ys, p, donors[ix['test']])}


def setup(f):
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    ix, genes, xg, symbols = fold(f)
    mk = marker_index(symbols, GDT)
    idx = make_sample(f, labels, donors)
    train, val, test = ix['training'], ix['validation'], ix['test']
    tg = train[labels[train] == 'gdT']
    fitted = np.isin(tg, idx)
    groups = {'fitted_target': tg[fitted], 'unseen_fitting_donor_target': tg[~fitted],
              'validation_target': val[labels[val] == 'gdT'], 'test_target': test[labels[test] == 'gdT']}
    dense = {g: xg[v].toarray().astype(np.float64) for g, v in groups.items()}
    donors_of = {g: donors[v] for g, v in groups.items()}
    mu_mk = np.asarray(xg[idx].mean(0)).ravel()[mk]
    xt = {k: torch.as_tensor(xg[ix[n]].toarray(), device=dev) for k, n in [('t', 'training'), ('v', 'validation'), ('s', 'test')]}
    return labels, donors, ix, xg, mk, idx, groups, dense, donors_of, mu_mk, xt


def stage_pca(folds):
    (OUT / 'pca_large').mkdir(parents=True, exist_ok=True)
    rows = []
    for f in folds:
        labels, donors, ix, xg, mk, idx, groups, dense, donors_of, mu_mk, xt = setup(f)
        np.savez_compressed(OUT / f'pca_large/sample_fold{f}.npz', cell_id=meta()['cell_id'][idx])
        t = labels[idx] == 'gdT'
        for cond in ['low', 'weighted']:
            start = time.monotonic()
            w = weights_for(labels[idx], cond)
            mu, comp, ev, h, energy, resid = exact_pca(xg[idx], w)
            np.savez_compressed(OUT / f'pca_large/fold{f}_{cond}.npz', components=comp.astype(np.float32),
                                mean=mu.astype(np.float32), eigenvalues=ev, weights=w)
            b = mu - comp.T @ (comp @ mu)
            rec = {'fold': f, 'condition': cond, 'cells': N, 'target_cells': int(t.sum()), 'pca_residual': resid,
                   'target_leverage_sum': float(h[t].sum()), 'target_leverage_mean': float(h[t].mean()),
                   'target_leverage_median': float(np.median(h[t])), 'target_leverage_max': float(h[t].max()),
                   'other_leverage_mean': float(h[~t].mean()), 'uniform_cell_leverage': WIDTH / N,
                   'target_cell_energy_over_eigenvalue50': float(np.median(energy[t]) / ev[49]),
                   'target_share_of_weighted_variance': float(energy[t].sum() / energy.sum()),
                   'eigenvalue_50': float(ev[49]), 'eigenvalue_51': float(ev[50]),
                   'trdc_gene_leverage': float(np.sum(comp[:, mk[2]] ** 2)), 'uniform_gene_leverage': WIDTH / comp.shape[1],
                   'errors_linear': errors(comp, b, False, groups, dense, donors_of, mk, mu_mk),
                   'errors_clipped': errors(comp, b, True, groups, dense, donors_of, mk, mu_mk),
                   'readout': readout(comp, xt, f, labels, donors, ix), 'seconds': time.monotonic() - start}
            rows.append(rec)
            ap = np.mean([v['AP'] for v in rec['readout']['test'].values()])
            e = rec['errors_clipped']
            print('F pca', f, cond, 'target cells take %.2f of 50 dims (mean %.3f, energy/ev50 %.2f) | TRDC lev %.4f | marker mse fitted %.2f unseen %.2f val %.2f test %.2f (mean-pred test %.2f) | cell mse fitted %.3f unseen %.3f | AP %.3f | %.0fs' % (
                rec['target_leverage_sum'], rec['target_leverage_mean'], rec['target_cell_energy_over_eigenvalue50'], rec['trdc_gene_leverage'],
                e['fitted_target']['marker_mse'], e['unseen_fitting_donor_target']['marker_mse'], e['validation_target']['marker_mse'],
                e['test_target']['marker_mse'], e['test_target']['marker_mean_predictor_mse'],
                e['fitted_target']['cell_mse_all_genes'], e['unseen_fitting_donor_target']['cell_mse_all_genes'], ap, rec['seconds']), flush=True)
            save(OUT / f'F_weighted_large_pca_fold{f}.json', [r for r in rows if r['fold'] == f])
        del xt
        torch.cuda.empty_cache()
    print('F_PCA_DONE', folds, flush=True)


def stage_relu(folds):
    (OUT / 'models_large').mkdir(parents=True, exist_ok=True)
    rows = []
    for f in folds:
        labels, donors, ix, xg, mk, idx, groups, dense, donors_of, mu_mk, xt = setup(f)
        saved = np.load(OUT / f'pca_large/sample_fold{f}.npz')['cell_id']
        assert np.array_equal(saved, meta()['cell_id'][idx])
        a = torch.as_tensor(xg[idx].toarray(), device=dev)
        for cond in ['low', 'weighted']:
            start = time.monotonic()
            p = np.load(OUT / f'pca_large/fold{f}_{cond}.npz')
            w0, mu = p['components'].astype(np.float64), p['mean'].astype(np.float64)
            w = torch.nn.Parameter(torch.as_tensor(w0, dtype=torch.float32, device=dev))
            b = torch.nn.Parameter(torch.as_tensor(mu - w0.T @ (w0 @ mu), dtype=torch.float32, device=dev))
            wts = torch.as_tensor(p['weights'], dtype=torch.float32, device=dev)
            opt = torch.optim.Adam([w, b], lr=3e-4)
            torch.manual_seed(SEED)
            torch.cuda.manual_seed_all(SEED)
            curve = []
            for epoch in range(0, 401):
                if epoch in (0, 100, 200, 400):
                    wn, bn = w.detach().cpu().numpy().astype(np.float64), b.detach().cpu().numpy().astype(np.float64)
                    e = errors(wn, bn, True, groups, dense, donors_of, mk, mu_mk)
                    curve.append({'epoch': epoch, 'errors': e, 'readout': readout(wn, xt, f, labels, donors, ix),
                                  'trdc_norm': float(np.linalg.norm(wn[:, mk[2]]))})
                if epoch == 400:
                    break
                for bi in torch.randperm(len(a), device=dev).split(1024):
                    opt.zero_grad(set_to_none=True)
                    pred = ((a[bi] @ w.T) @ w + b).relu()
                    (((pred - a[bi]) ** 2).mean(1) * wts[bi]).mean().backward()
                    opt.step()
            np.savez_compressed(OUT / f'models_large/fold{f}_relu_{cond}.npz', W=w.detach().cpu().numpy(), b=b.detach().cpu().numpy())
            rows.append({'fold': f, 'condition': cond, 'curve': curve, 'seconds': time.monotonic() - start})
            for c in curve:
                e = c['errors']
                print('F relu', f, cond, 'epoch', c['epoch'], 'marker mse fitted %.2f unseen %.2f val %.2f test %.2f | cell mse fitted %.3f unseen %.3f | AP %.3f | TRDC norm %.3f' % (
                    e['fitted_target']['marker_mse'], e['unseen_fitting_donor_target']['marker_mse'], e['validation_target']['marker_mse'],
                    e['test_target']['marker_mse'], e['fitted_target']['cell_mse_all_genes'], e['unseen_fitting_donor_target']['cell_mse_all_genes'],
                    np.mean([v['AP'] for v in c['readout']['test'].values()]), c['trdc_norm']), flush=True)
            save(OUT / f'F_weighted_large_relu_fold{f}.json', [r for r in rows if r['fold'] == f])
        del a, xt
        torch.cuda.empty_cache()
    print('F_RELU_DONE', folds, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    meta()
    {'pca': stage_pca, 'relu': stage_relu}[sys.argv[1]]([int(v) for v in sys.argv[2:]] or [0, 1, 2, 3])
