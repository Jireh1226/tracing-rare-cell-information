"""Shared pieces for analysis G: linear ceiling, trained readouts, excess, NMF, tied-model trainer."""
import numpy as np
import torch

dev = torch.device('cuda')


def _t(a, dtype=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)


def ceiling_eigs(f_test):
    """Eigenvalues (descending) of the correlation matrix of the evaluation features."""
    f = _t(f_test, torch.float64)
    f = f - f.mean(0)
    f = f / f.std(0, unbiased=False).clamp_min(1e-12)
    n, k = f.shape
    c = (f.T @ f) / n if k <= n else (f @ f.T) / n
    return torch.linalg.eigvalsh(c).flip(0).clamp_min(0).cpu().numpy()


def ceiling(f_test, m):
    """Largest summed R2 any affine readout from any m-dimensional code can reach on these cells."""
    ev = ceiling_eigs(f_test)
    return float(ev[:m + 1].sum())


def r2_test(pred, truth):
    """Per-feature R2 against the evaluation-set mean."""
    truth = np.asarray(truth, np.float64)
    sse = ((truth - pred) ** 2).sum(0)
    sst = ((truth - truth.mean(0)) ** 2).sum(0)
    return 1 - sse / np.maximum(sst, 1e-300)


def fit_readouts(ztr, ftr, zva, fva, zte, fte, seed=0, hidden=512, epochs=150, patience=10, return_pred=False):
    """Ridge and MLP readouts of the features from the code. Returns per-feature R2 on test and validation."""
    mu, sd = ztr.mean(0), ztr.std(0)
    sd = np.where(sd > 0, sd, 1)
    fm, fs = ftr.mean(0), ftr.std(0)
    fs = np.where(fs > 0, fs, 1)
    a, b, c = [_t((z - mu) / sd) for z in (ztr, zva, zte)]
    ya, yb = _t((ftr - fm) / fs), _t((fva - fm) / fs)
    out = {}
    # ridge, penalty chosen per feature on validation donors
    a64, ya64 = a.double(), ya.double()
    g = a64.T @ a64
    xty = a64.T @ ya64
    best = torch.full((ya.shape[1],), float('inf'), device=dev, dtype=torch.float64)
    coef = torch.zeros((a.shape[1], ya.shape[1]), device=dev, dtype=torch.float64)
    for lam in [1e-4, 1e-3, 1e-2, 1e-1, 1.]:
        w = torch.linalg.solve(g + lam * len(a) * torch.eye(a.shape[1], device=dev, dtype=torch.float64), xty)
        err = ((b.double() @ w - yb.double()) ** 2).mean(0)
        better = err < best
        best = torch.where(better, err, best)
        coef[:, better] = w[:, better]
    unscale = lambda p: p.cpu().numpy().astype(np.float64) * fs + fm
    lin_pred = unscale(c.double() @ coef)
    out['lin'] = r2_test(lin_pred, fte)
    out['lin_val'] = r2_test(unscale(b.double() @ coef), fva)
    # MLP
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    net = torch.nn.Sequential(torch.nn.Linear(a.shape[1], hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                              torch.nn.Linear(hidden, ya.shape[1])).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-6)
    top, top_epoch, state = float('inf'), 0, None
    for epoch in range(1, epochs + 1):
        net.train()
        for idx in torch.randperm(len(a), device=dev).split(1024):
            opt.zero_grad(set_to_none=True)
            ((net(a[idx]) - ya[idx]) ** 2).mean().backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(torch.cat([((net(b[i:i + 8192]) - yb[i:i + 8192]) ** 2).mean(1) for i in range(0, len(b), 8192)]).mean())
        if vl < top - 1e-6:
            top, top_epoch = vl, epoch
            state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if epoch - top_epoch >= patience:
            break
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        pc = torch.cat([net(c[i:i + 8192]) for i in range(0, len(c), 8192)])
        pb = torch.cat([net(b[i:i + 8192]) for i in range(0, len(b), 8192)])
    nl_pred = unscale(pc)
    out['nl'] = r2_test(nl_pred, fte)
    if return_pred:
        out['pred_lin'], out['pred_nl'] = lin_pred, nl_pred
    out['nl_val'] = r2_test(unscale(pb), fva)
    out['mlp_epochs'] = epoch
    out['mlp_best_epoch'] = top_epoch
    return out


def excess(r2, f_test, m, order_by=None):
    """Excess of summed R2 over the linear ceiling, for all features and for the best prefix."""
    r2 = np.asarray(r2, np.float64)
    full = float(r2.sum() - ceiling(f_test, m))
    res = {'S': float(r2.sum()), 'ceiling': ceiling(f_test, m), 'excess': full, 'features': int(len(r2))}
    if order_by is not None and len(r2) > m + 2:
        order = np.argsort(-np.asarray(order_by))
        sizes = sorted(set(np.unique(np.linspace(m + 2, len(r2), 25).astype(int)).tolist()))
        best = (-np.inf, None, None, None)
        curve = []
        for n in sizes:
            sel = order[:n]
            s, c = float(r2[sel].sum()), ceiling(f_test[:, sel], m)
            curve.append({'n': int(n), 'S': s, 'ceiling': c, 'excess': s - c})
            if s - c > best[0]:
                best = (s - c, int(n), s, c)
        res.update({'prefix_excess': best[0], 'prefix_n': best[1], 'prefix_S': best[2], 'prefix_ceiling': best[3],
                    'prefix_curve': curve})
    return res


def train_tied(x, m, relu=True, weights=None, steps=8000, lr=3e-3, seed=0, init=None):
    """Tied model x_hat = t(W'W x + b) trained on x (rows = samples)."""
    torch.manual_seed(seed)
    xt = _t(x)
    wt = torch.ones(len(xt), device=dev) if weights is None else _t(weights)
    n = xt.shape[1]
    w = torch.nn.Parameter((torch.randn(m, n, device=dev) / n ** .5) if init is None else _t(init[0]))
    b = torch.nn.Parameter(torch.zeros(n, device=dev) if init is None else _t(init[1]))
    opt = torch.optim.Adam([w, b], lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(steps * .6), int(steps * .85)], .3)
    for _ in range(steps):
        idx = torch.randint(0, len(xt), (1024,), device=dev)
        p = (xt[idx] @ w.T) @ w + b
        if relu:
            p = p.relu()
        loss = (((p - xt[idx]) ** 2).mean(1) * wt[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return w.detach().cpu().numpy().astype(np.float64), b.detach().cpu().numpy().astype(np.float64)


def pca_code(x, m, weights=None):
    wt = np.ones(len(x)) if weights is None else np.asarray(weights, float)
    wt = wt / wt.sum()
    mu = wt @ x
    c = _t((x - mu) * np.sqrt(wt)[:, None], torch.float64)
    cov = c.T @ c
    _, v = torch.linalg.eigh(cov)
    w = v.flip(1)[:, :m].T.cpu().numpy()
    return w, mu - w.T @ (w @ mu)


def decode(x, w, b, relu):
    p = (x @ w.T) @ w + b
    return np.maximum(p, 0) if relu else p


def nmf_fit(x, k, iters=300, seed=0):
    """Frobenius NMF by multiplicative updates: x ~ a @ h, rows of h scaled to unit norm."""
    torch.manual_seed(seed)
    xt = _t(x)
    scale = float(xt.mean().sqrt() / k ** .5)
    a = torch.rand(xt.shape[0], k, device=dev) * scale
    h = torch.rand(k, xt.shape[1], device=dev) * scale
    eps = 1e-10
    for _ in range(iters):
        a *= (xt @ h.T) / (a @ (h @ h.T) + eps)
        h *= (a.T @ xt) / ((a.T @ a) @ h + eps)
    norm = h.norm(dim=1).clamp_min(eps)
    return (h / norm[:, None]).cpu().numpy(), float(((xt - (a * norm) @ (h / norm[:, None])) ** 2).mean())


def nmf_project(x, h, iters=200):
    """Non-negative activations of rows of x on a fixed dictionary h."""
    ht = _t(h)
    hh = ht @ ht.T
    out = []
    for i in range(0, x.shape[0], 20000):
        xt = _t(x[i:i + 20000].toarray() if hasattr(x, 'toarray') else x[i:i + 20000])
        xh = xt @ ht.T
        a = torch.full_like(xh, float(xh.mean().clamp_min(1e-6)))
        for _ in range(iters):
            a *= xh / (a @ hh + 1e-10)
        out.append(a.cpu().numpy())
    return np.concatenate(out)
