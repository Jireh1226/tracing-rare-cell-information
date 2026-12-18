"""S. Synthetic controls with known ground truth for the diagnostics in diag.py.

Regimes (target coordinate is feature 0 in every regime):
  superposition  40 independent sparse features (5% active, U[0,1]) in 10 dimensions
  dedicated      the same data in 40 dimensions
  pooling        10 groups of 4 features sharing activation and amplitude; each feature keeps a
                 private 20% component; 10 dimensions (one per group)
  pooling_dense  the pooling data with groups active 50% of the time (added after the sparse pooling
                 regime proved to be a mixture for the ReLU model, as the anchor paper describes)
  neglect        superposition data, but the target is active in 0.5% of training rows
  memorization   200 independent sparse features, 10 dimensions, 2,000 rows; the target is active
                 in 10 rows, and those rows carry 5% of the loss (as in the weighted condition)
Each regime: tied ReLU model, tied linear model and exact (weighted) PCA, 5 seeds.
Held-out rows always have the target active 5% of the time.
"""
import json
import sys

import numpy as np
import torch

from common import OUT, save
from diag import diagnostics, geometry_of

REGIMES = ['superposition', 'dedicated', 'pooling', 'neglect', 'memorization']


def sparse(rng, rows, n, p):
    return rng.uniform(size=(rows, n)) * (rng.random((rows, n)) < p)


def make(regime, seed):
    rng = np.random.default_rng(1000 + seed)
    weights = None
    if regime in ('superposition', 'dedicated', 'neglect'):
        n, m, rows = 40, (40 if regime == 'dedicated' else 10), 4000
        train, test = sparse(rng, rows, n, .05), sparse(rng, 5000, n, .05)
        if regime == 'neglect':
            train[:, 0] = rng.uniform(size=rows) * (rng.random(rows) < .005)
    elif regime in ('pooling', 'pooling_dense'):
        n, m, rows = 40, 10, 4000
        density = .05 if regime == 'pooling' else .5

        def grouped(r):
            act = rng.random((r, 10)) < density
            shared = rng.uniform(size=(r, 10))
            priv = rng.uniform(size=(r, 40))
            return np.repeat(act, 4, axis=1) * (.8 * np.repeat(shared, 4, axis=1) + .2 * priv)
        train, test = grouped(rows), grouped(5000)
    elif regime == 'memorization':
        n, m, rows = 200, 10, 2000
        train, test = sparse(rng, rows, n, .05), sparse(rng, 5000, n, .05)
        train[:, 0] = 0
        active = rng.choice(rows, 10, replace=False)
        train[active, 0] = rng.uniform(size=10)
        weights = np.ones(rows)
        p = 10 / rows
        weights[active] = .05 * (1 - p) / (p * .95)
        weights /= weights.mean()
    return train.astype(np.float64), test.astype(np.float64), m, weights


def fit(train, m, relu, weights, seed, steps=6000):
    torch.manual_seed(seed)
    x = torch.as_tensor(train, dtype=torch.float32)
    wt = torch.ones(len(x)) if weights is None else torch.as_tensor(weights, dtype=torch.float32)
    n = x.shape[1]
    w = torch.nn.Parameter(torch.randn(m, n) / n ** .5)
    b = torch.nn.Parameter(torch.zeros(n))
    opt = torch.optim.Adam([w, b], lr=3e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [4000, 5000], .3)
    for _ in range(steps):
        idx = torch.randint(0, len(x), (512,))
        p = (x[idx] @ w.T) @ w + b
        if relu:
            p = p.relu()
        loss = (((p - x[idx]) ** 2).mean(1) * wt[idx]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return w.detach().numpy().astype(np.float64), b.detach().numpy().astype(np.float64)


def pca(train, m, weights):
    wt = np.ones(len(train)) if weights is None else weights
    wt = wt / wt.sum()
    mu = wt @ train
    c = (train - mu) * np.sqrt(wt)[:, None]
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    w = vt[:m]
    return w, mu - w.T @ (w @ mu)


def main(regimes, tag):
    rows = []
    for regime in regimes:
        for seed in range(5):
            train, test, m, weights = make(regime, seed)
            wt = np.ones(len(train)) if weights is None else weights
            models = {'relu': (*fit(train, m, True, weights, seed), True),
                      'linear': (*fit(train, m, False, weights, seed), False),
                      'pca': (*pca(train, m, weights), False)}
            for name, (w, b, relu) in models.items():
                wj = w[:, 0]
                ctx = (train @ w.T) @ wj - (wj @ wj) * train[:, 0]
                active = train[:, 0] > 0
                d = diagnostics(w, b, relu, test, 0, np.zeros(len(test), int), float(np.average(ctx, weights=wt)),
                                float(np.average(train[:, 0], weights=wt)), np.random.default_rng(seed),
                                train=train[active] if regime == 'memorization' else train)
                d.update(geometry_of(w, 0))
                # fitted-versus-held-out error on rows where the target is active
                t = (lambda a: np.maximum(a, 0)) if relu else (lambda a: a)
                on = test[:, 0] > 0
                err = lambda xx: float(np.mean((t((xx @ w.T) @ wj + b[0]) - xx[:, 0]) ** 2))
                d['active_mse_fitted'] = err(train[active])
                d['active_mse_heldout'] = err(test[on])
                rows.append({'regime': regime, 'seed': seed, 'model': name, 'n': test.shape[1], 'm': m, **d})
            r = rows[-3]
            print('S', regime, seed, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
            save(OUT / f'S_synthetic{tag}.json', rows)
    print('S_DONE', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    if len(sys.argv) > 1:
        main(sys.argv[2:], sys.argv[1])
    else:
        main(REGIMES, '')
