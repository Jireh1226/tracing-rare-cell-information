"""Independent numerical interpretation of SCA, separate from preserved v1."""
import math
from pathlib import Path
import sys
import numpy as np
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT), str(ROOT/'amendment_v2')]
from sca_reference import neighborhood_logp, signed_surprisal, leading_vectors


def rank_statistics(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError('Finite matrix with at least two rows required')
    return rankdata(x, axis=0, method='average').astype(np.float32), np.full(x.shape[1], (len(x)+1)/12)


def correction_from_minima(minimum):
    minimum = np.sort(np.asarray(minimum, dtype=float))
    if not np.isfinite(minimum).all() or np.any((minimum < 0)|(minimum > 1)):
        raise ValueError('Invalid probability')
    x = -np.log1p(-np.minimum(minimum, 1-np.finfo(float).eps))
    y = -np.log1p(-np.arange(len(x))/len(x))
    if x@x <= 0:
        raise FloatingPointError('Degenerate correction fit')
    return max(1, math.ceil(float(x@y/(x@x))))


def effective_tests(ranks, variance, rng, k=6, trials=1000):
    draws = rng.integers(0, len(ranks), size=(trials, k))
    logp, _ = neighborhood_logp(ranks, variance, draws)
    minimum = np.exp(logp.min(1))
    return correction_from_minima(minimum), draws, minimum


def corrected(minimum, exponent):
    with np.errstate(divide='ignore'):
        return -np.expm1(exponent*np.log1p(-np.asarray(minimum)))


def audit_seed(fold, seed, condition, stream):
    return np.random.default_rng(np.random.SeedSequence([936821, fold, seed, condition, stream]))
