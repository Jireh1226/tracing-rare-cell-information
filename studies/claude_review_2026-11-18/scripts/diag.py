"""One set of diagnostics, applied unchanged to synthetic controls and to the biological models.

For a tied model x_hat = t(W'W x + b) and one input coordinate j:
  own term      s = ||w_j||^2 x_j
  context term  c = sum over k != j of (w_j . w_k) x_k
All "replace by mean" variants use training means, so the decoder threshold stays where training
put it. Variance-normalised quantities use the within-group variance of x_j on the evaluation cells.
"""
import numpy as np


def _within(v, g):
    """Subtract group means (g: integer codes)."""
    out = v.astype(np.float64).copy()
    for k in np.unique(g):
        out[g == k] -= out[g == k].mean(0)
    return out


def diagnostics(w, b, relu, x, j, groups, cbar, own_bar, rng, n_perm=20, train=None):
    """w: m x n, b: n, x: cells x n (evaluation), groups: codes for within-group centring/permutation.

    cbar: training mean of the context term for j; own_bar: training mean of x_j.
    train: optional (x_train_rows,) to report the fitted-row error for the same coordinate.
    """
    t = (lambda a: np.maximum(a, 0)) if relu else (lambda a: a)
    wj = w[:, j]
    n2 = float(wj @ wj)
    xj = x[:, j].astype(np.float64)
    z = x @ w.T
    c = z @ wj - n2 * xj
    var = float(np.mean(_within(xj[:, None], groups) ** 2))
    if var <= 0:
        return None

    def skill(pred, truth=xj):
        """1 - MSE / within-group variance of the truth."""
        return float(1 - np.mean((pred - truth) ** 2) / var)

    def variation(pred, truth=xj):
        """(2 Cov - Var(pred)) / Var(truth), within group: the part of skill not due to mean offsets."""
        p, y = _within(pred[:, None], groups)[:, 0], _within(truth[:, None], groups)[:, 0]
        return float((2 * np.mean(p * y) - np.mean(p * p)) / var)

    full = t(n2 * xj + c + b[j])
    mean_ctx = t(n2 * xj + cbar + b[j])
    mean_own = t(n2 * own_bar + c + b[j])
    out = {'norm2': n2, 'variance': var, 'factual_skill': skill(full), 'factual_variation': variation(full),
           'context_variation_benefit': skill(full) - skill(mean_ctx),
           'own_variation_benefit': skill(full) - skill(mean_own),
           'own_only_variation': variation(mean_ctx), 'context_only_variation': variation(mean_own)}
    # correlation between the context term and the coordinate itself (pooling shows up here)
    cw, xw = _within(c[:, None], groups)[:, 0], _within(xj[:, None], groups)[:, 0]
    denom = np.sqrt(np.mean(cw * cw) * np.mean(xw * xw))
    out['context_target_correlation'] = float(np.mean(cw * xw) / denom) if denom > 0 else 0.
    # linear channel capacity under the product distribution: best linear recovery of x_j from the
    # code if x_j varied independently of the other coordinates
    zo = _within(z - np.outer(xj, wj), groups)
    sigma = zo.T @ zo / len(zo)
    q = var * float(wj @ np.linalg.solve(sigma + 1e-9 * np.trace(sigma) / len(sigma) * np.eye(len(sigma)), wj))
    out['linear_channel_capacity'] = q / (1 + q)
    # the model's own decoder on cells whose x_j is permuted within group (product distribution)
    sk, vr = [], []
    for _ in range(n_perm):
        xp = xj.copy()
        for k in np.unique(groups):
            ii = np.flatnonzero(groups == k)
            xp[ii] = xp[rng.permutation(ii)]
        pred = t(n2 * xp + c + b[j])
        sk.append(skill(pred, xp))
        vr.append(variation(pred, xp))
    out['permuted_own_skill'] = float(np.mean(sk))
    out['permuted_own_variation'] = float(np.mean(vr))
    if train is not None:
        xt = train
        ft = t((xt @ w.T) @ wj + b[j])
        vt = float(np.var(xt[:, j]))
        out['fitted_skill'] = float(1 - np.mean((ft - xt[:, j]) ** 2) / vt) if vt > 0 else None
    return out


def geometry_of(w, j):
    w = np.asarray(w, np.float64)
    n2 = np.sum(w * w, axis=0)
    den = np.sum((w.T @ w[:, j]) ** 2)
    d = float(n2[j] ** 2 / den) if den > 0 else 0.
    _, s, v = np.linalg.svd(w, full_matrices=False)
    r = int((s > max(w.shape) * np.finfo(float).eps * s[0]).sum())
    lev = float(np.sum(v[:r, j] ** 2))
    return {'D': d, 'leverage': lev, 'leverage_over_uniform': lev / (r / w.shape[1]), 'norm': float(np.sqrt(n2[j]))}
