"""Pure numerical and sampling primitives for the approved tied-AE study."""
import random

import numpy as np
import torch
from scipy.linalg import eigh
from torch import nn


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)


class TiedAE(nn.Module):
    def __init__(self, genes, width, relu=True):
        super().__init__()
        self.W = nn.Parameter(torch.empty(width, genes))
        self.b = nn.Parameter(torch.zeros(genes))
        # Row scale is approximately orthonormal before learning, independent
        # of bottleneck width. Same initialization is used for both decoders.
        nn.init.normal_(self.W, mean=0.0, std=genes**-0.5)
        self.relu = relu

    def encode(self, x):
        return x @ self.W.T

    def forward(self, x):
        pre = self.encode(x) @ self.W + self.b
        return torch.relu(pre) if self.relu else pre


def squared_loss(pred, truth, weights=None):
    per_cell = (pred - truth).square().mean(dim=1)
    # Weights have mean one over the whole training pool. Do NOT normalize
    # within a minibatch: that would change the specified empirical objective.
    return per_cell.mean() if weights is None else (per_cell * weights).mean()


def restored_weights(target_mask, desired_share=0.05):
    mask = np.asarray(target_mask, dtype=bool)
    p = mask.mean()
    if not 0 < p < 1:
        raise ValueError('Need both target and other cells')
    return np.where(mask, desired_share/p, (1-desired_share)/(1-p))


def dimensionality(W):
    W = np.asarray(W, dtype=np.float64)
    norm2 = np.einsum('ij,ij->j', W, W)
    denominator = np.einsum('ij,ij->j', W, (W @ W.T) @ W)
    result = np.zeros_like(norm2)
    valid = (norm2 > 0) & (denominator > 0)
    result[valid] = norm2[valid]**2 / denominator[valid]
    return result, np.sqrt(norm2)


def cross_term_outputs(x, W, b, targets, sources, relu=True, reference_mean=None):
    """Intact, removed, and mean-replacement outputs on requested genes.

    Remove off-diagonal contributions only. Positive ablated-minus-intact MSE
    therefore means helpful contributions were removed. No encoder is changed.
    """
    x, W, b = np.asarray(x), np.asarray(W), np.asarray(b)
    targets, sources = np.asarray(targets, dtype=int), np.asarray(sources, dtype=int)
    rows = W[:, targets].T @ W
    intact = x @ rows.T + b[targets]
    coefficients = rows[:, sources].copy()
    coefficients[targets[:, None] == sources[None, :]] = 0
    contribution = x[:, sources] @ coefficients.T
    removed = intact - contribution
    mean_replaced = None
    if reference_mean is not None:
        constant = np.asarray(reference_mean)[sources] @ coefficients.T
        mean_replaced = removed + constant
    if relu:
        intact, removed = np.maximum(intact, 0), np.maximum(removed, 0)
        if mean_replaced is not None:
            mean_replaced = np.maximum(mean_replaced, 0)
    return intact, removed, mean_replaced, contribution


def weighted_pca(x, width, weights=None):
    x = np.asarray(x, dtype=np.float64)
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=np.float64)
    assert (w >= 0).all() and w.sum() > 0
    mu = np.average(x, axis=0, weights=w)
    centered = x - mu
    covariance = (centered.T * w) @ centered / w.sum()
    values, vectors = eigh(covariance, subset_by_index=[x.shape[1]-width, x.shape[1]-1])
    W = vectors[:, ::-1].T.copy()
    b = mu - (mu @ W.T) @ W
    loss = np.sum(covariance.diagonal()) - np.sum(values)
    return W, b, values[::-1], max(float(loss), 0.0)/x.shape[1]


def allocate(total, capacities):
    keys = sorted(capacities)
    cap = np.array([capacities[k] for k in keys], dtype=int)
    if total < 0 or total > cap.sum():
        raise ValueError('Insufficient capacity')
    if total == 0:
        return {k: 0 for k in keys}
    ideal = total * cap / cap.sum()
    counts = np.floor(ideal).astype(int)
    order = sorted(range(len(keys)), key=lambda i: (-(ideal[i]-counts[i]), keys[i]))
    for i in order[:total-int(counts.sum())]:
        counts[i] += 1
    assert counts.sum() == total and (counts <= cap).all()
    return dict(zip(keys, counts.tolist()))


def stratified_draw(rows, donors, labels, n, seed):
    groups = {}
    for row in np.asarray(rows, dtype=int):
        groups.setdefault((str(donors[row]), str(labels[row])), []).append(int(row))
    quotas = allocate(n, {k: len(v) for k,v in groups.items()})
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.permutation(groups[k])[:quotas[k]] for k in sorted(groups)]))


def paired_draws(rows, donors, labels, n, seed, target='cDC2'):
    groups = {}
    for row in np.asarray(rows, dtype=int):
        groups.setdefault((str(donors[row]), str(labels[row])), []).append(int(row))
    positive = {k: len(v) for k,v in groups.items() if k[1] == target}
    negative = {k: len(v) for k,v in groups.items() if k[1] != target}
    assert n % 200 == 0
    high_pos = allocate(n//20, positive)
    low_pos = allocate(n//200, high_pos)
    low_neg = allocate(n-n//200, negative)
    high_neg = allocate(n-n//20, low_neg)
    rng = np.random.default_rng(seed)
    ordered = {k: rng.permutation(groups[k]) for k in sorted(groups)}
    samples = {}
    for name, pc, nc in [('low', low_pos, low_neg), ('high', high_pos, high_neg)]:
        samples[name] = np.sort(np.concatenate([ordered[k][:v] for k,v in {**pc, **nc}.items()]))
        assert len(samples[name]) == n and len(np.unique(samples[name])) == n
    return samples


def synthetic_data(seed):
    rng = np.random.default_rng(seed)
    amplitudes = rng.uniform(size=(2400,32))
    active = rng.random((2400,32)) < .05
    order = rng.permutation(2400)
    result = {}
    for name, count in [('low',12), ('high',120)]:
        mask = active.copy()
        mask[:,0] = False
        mask[order[:count],0] = True
        result[name] = (amplitudes * mask).astype(np.float32)
    for name, n in [('validation',2000), ('test',5000)]:
        result[name] = (rng.uniform(size=(n,32)) * (rng.random((n,32)) < .05)).astype(np.float32)
    return result
