"""Independent SCA reimplementation from the published equations and supplement."""
import math
import time

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.special import log_ndtr
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors


def rank_statistics(x):
    x = np.asarray(x, dtype=np.float64)
    n, g = x.shape
    ranks = rankdata(x, method='average', axis=0).astype(np.float32)
    tie_terms = np.empty(g)
    for j in range(g):
        _, counts = np.unique(x[:, j], return_counts=True)
        counts = counts.astype(np.float64)
        tie_terms[j] = np.sum(counts ** 3 - counts)
    variance_factor = ((n + 1) - tie_terms / (n * (n - 1))) / 12
    return ranks, np.maximum(variance_factor, 0)


def neighborhood_logp(ranks, variance_factor, neighborhoods):
    n, g = ranks.shape
    rows, k = neighborhoods.shape
    assert 0 < k < n
    adjacency = sparse.csr_matrix((np.ones(rows*k),
        (np.repeat(np.arange(rows), k), neighborhoods.ravel())), shape=(rows, n))
    ranksum = adjacency @ ranks
    u = ranksum - k * (k + 1) / 2
    center = k * (n - k) / 2
    sd = np.sqrt(k * (n - k) * variance_factor)
    z = np.divide(u-center, sd, out=np.zeros_like(u), where=sd>0)
    logp = np.minimum(0., math.log(2) + log_ndtr(-np.abs(z)))
    return logp, np.sign(z)


def effective_tests(ranks, variance_factor, seed, k=6, trials=1000):
    rng = np.random.default_rng(seed)
    random_sets = np.stack([rng.choice(len(ranks), k, replace=False) for _ in range(trials)])
    logp, _ = neighborhood_logp(ranks, variance_factor, random_sets)
    minimum = np.sort(np.exp(logp.min(1)))
    # Exclude the infinite empirical-CDF endpoint, before any data outcomes.
    x = -np.log1p(-np.minimum(minimum[:-1], 1-np.finfo(float).eps))
    y = -np.log1p(-np.arange(1, trials)/trials)
    if not np.isfinite(x).all() or float(x@x) <= 0:
        raise FloatingPointError('Cannot estimate the SCA correction exponent')
    return max(1, math.ceil(float(x@y/(x@x))))


def signed_surprisal(logp, signs, exponent):
    p = np.exp(np.maximum(logp, np.log(np.finfo(float).tiny)))
    with np.errstate(divide='ignore', invalid='raise', over='raise'):
        corrected = -np.expm1(exponent * np.log1p(-p))
        score = -np.log(np.maximum(corrected, np.finfo(float).tiny)) * signs
    if not np.isfinite(score).all():
        raise FloatingPointError('Invalid SCA scores')
    return score


def leading_vectors(x, width, centered=False):
    mean = x.mean(0) if centered else np.zeros(x.shape[1])
    centered_x = x-mean if centered else x
    gram = centered_x.T @ centered_x / len(x)
    values, vectors = eigh(gram, subset_by_index=[x.shape[1]-width, x.shape[1]-1])
    return vectors[:, ::-1].copy(), values[::-1].copy(), mean


def fit_sca(x, width, seed, iterations=3, neighbors=5, trials=1000):
    wall, cpu = time.monotonic(), time.process_time()
    x = np.asarray(x, dtype=np.float64)
    assert np.isfinite(x).all() and 0 < width < x.shape[1]
    ranks, variance_factor = rank_statistics(x)
    exponent = effective_tests(ranks, variance_factor, seed+710000, neighbors+1, trials)
    loadings, eigenvalues, mean = leading_vectors(x, width, centered=True)
    embedding = (x-mean) @ loadings
    history = []
    for iteration in range(iterations):
        # Explicit query includes self; remove it if returned and prepend exactly
        # once, so coincident rows cannot accidentally exclude the focal cell.
        nn = NearestNeighbors(n_neighbors=neighbors+1, algorithm='brute', metric='euclidean', n_jobs=1)
        found = nn.fit(embedding).kneighbors(embedding, return_distance=False)
        hood = np.empty_like(found)
        for i, row in enumerate(found):
            other = row[row != i][:neighbors]
            assert len(other) == neighbors
            hood[i] = np.r_[i, other]
        logp, signs = neighborhood_logp(ranks, variance_factor, hood)
        surprise = signed_surprisal(logp, signs, exponent)
        loadings, eigenvalues, _ = leading_vectors(surprise, width)
        embedding = x @ loadings
        history.append({'iteration': iteration+1, 'eigenvalues': eigenvalues.tolist(),
                        'wall_seconds': time.monotonic()-wall,
                        'cpu_seconds': time.process_time()-cpu})
        del surprise, logp, signs, nn, found, hood
    return loadings, {'width': width, 'seed': seed, 'neighbors_excluding_self': neighbors,
        'neighborhood_size': neighbors+1, 'iterations': iterations, 'correction_trials': trials,
        'effective_tests': exponent, 'history': history, 'wall_seconds': time.monotonic()-wall,
        'cpu_seconds': time.process_time()-cpu, 'implementation': 'independent paper-based SCA'}
