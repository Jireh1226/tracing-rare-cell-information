"""Synthetic controls (2026-12-13): which diagnostics separate superposition from low-rank correlated data?
Toy A: 40 dense measurements driven by 5 shared factors (no superposition possible or needed).
Toy B: 40 independent sparse features (Elhage et al. 2022 setting), 5 hidden dimensions.
Same tied ReLU-output model, same diagnostics. CPU only, seconds.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
import json
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
n, m = 40, 5
rng = np.random.default_rng(0)
L = rng.uniform(0.2, 1.0, size=(n, 5)) * (rng.random((n, 5)) < 0.6)


def toy_a(k):
    f = rng.uniform(0, 1, size=(k, 5))
    return f @ L.T + 0.05 * rng.normal(size=(k, n)).clip(-2, 2) + 0.1


def toy_b(k, active=0.03):
    return rng.uniform(0, 1, size=(k, n)) * (rng.random((k, n)) < active)


def pca_loss(xtr, xte):
    mu = xtr.mean(0)
    u = np.linalg.svd(xtr - mu, full_matrices=False)[2][:m]
    rec = mu + (xte - mu) @ u.T @ u
    return float(((rec - xte) ** 2).mean()), u, rec


def train(xtr, relu=True, steps=6000, restarts=4):
    # restart 0 starts from the exact PCA solution (as the cohort fits do); the others start at random
    best = None
    xt = torch.tensor(xtr, dtype=torch.float32)
    mu0 = xtr.mean(0)
    u0 = np.linalg.svd(xtr - mu0, full_matrices=False)[2][:m]
    for r in range(restarts):
        torch.manual_seed(r)
        if r == 0:
            W = torch.nn.Parameter(torch.tensor(u0, dtype=torch.float32))
            b = torch.nn.Parameter(torch.tensor(mu0 - u0.T @ (u0 @ mu0), dtype=torch.float32))
        else:
            W = torch.nn.Parameter(torch.randn(m, n) * 0.3)
            b = torch.nn.Parameter(torch.zeros(n))
        opt = torch.optim.Adam([W, b], lr=3e-3)
        for s in range(steps):
            idx = torch.randint(0, len(xt), (2048,))
            xb = xt[idx]
            pre = xb @ W.T @ W + b
            loss = (((torch.relu(pre) if relu else pre) - xb) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            full = ((torch.relu(xt @ W.T @ W + b) - xt) ** 2).mean().item()
        if best is None or full < best[0]:
            best = (full, W.detach().numpy().astype(float), b.detach().numpy().astype(float))
    return best[1], best[2]


def diag(name, gen):
    xtr, xte = gen(60000), gen(20000)
    pl, u, prec = pca_loss(xtr, xte)
    W, b = train(xtr)
    pre = xte @ W.T @ W + b
    rec = np.maximum(pre, 0)
    rl = float(((rec - xte) ** 2).mean())
    def r2(r):
        return 1 - ((r - xte) ** 2).sum(0) / ((xte - xte.mean(0)) ** 2).sum(0)
    norms = np.linalg.norm(W, axis=0)
    what = W / np.maximum(norms, 1e-12)
    D = norms ** 2 / ((what.T @ W) ** 2).sum(1)
    Dp = (u ** 2).sum(0)
    zero = xte == 0
    out = dict(
        rank_WtW=int(np.linalg.matrix_rank(W.T @ W)), n_inputs=n, hidden=m,
        criterion_WtW_singular=True,
        mean_feature_dimensionality_relu=float(D.mean()), mean_feature_dimensionality_pca=float(Dp.mean()),
        max_abs_cosine_mean=float(np.mean(np.max(np.abs(what.T @ what) - np.eye(n), axis=1))),
        pca_test_mse=pl, relu_test_mse=rl, relu_over_pca=rl / pl,
        inputs_recovered_r2_above_half_pca=int((r2(prec) > 0.5).sum()), inputs_recovered_r2_above_half_relu=int((r2(rec) > 0.5).sum()),
        columns_with_norm_above_half=int((norms > 0.5).sum()),
        negative_bias_fraction=float((b < 0).mean()),
        closed_when_absent=float((pre[zero] <= 0).mean()) if zero.any() else None,
        closed_when_present=float((pre[~zero] <= 0).mean()))
    print(name, json.dumps(out, indent=1))
    return out


res = dict(dense_low_rank=diag('A dense correlated low-rank', toy_a), sparse_independent=diag('B sparse independent', toy_b))
(Path(__file__).resolve().parent / 'toy_results.json').write_text(json.dumps(res, indent=1) + '\n')
