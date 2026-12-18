import numpy as np
from scipy.stats import mannwhitneyu
from sca_reference import rank_statistics, neighborhood_logp, signed_surprisal, fit_sca


def test_rank_probabilities_match_independent_tie_corrected_test():
    rng = np.random.default_rng(12)
    x = rng.integers(0, 4, size=(30, 5)).astype(float)
    x[:, 4] = 0
    hoods = np.array([[0, 2, 3, 7, 11, 22], [1, 5, 8, 15, 21, 24]])
    ranks, variance = rank_statistics(x)
    logp, signs = neighborhood_logp(ranks, variance, hoods)
    for i, hood in enumerate(hoods):
        rest = np.setdiff1d(np.arange(len(x)), hood)
        for j in range(x.shape[1]):
            if np.ptp(x[:, j]) == 0:
                # SciPy's uncorrected 0/0 statistic is undefined here. The
                # declared constant-gene convention is p=1, zero surprise.
                assert logp[i, j] == 0 and signs[i, j] == 0
                continue
            result = mannwhitneyu(x[hood, j], x[rest, j], method='asymptotic',
                                  alternative='two-sided', use_continuity=False)
            np.testing.assert_allclose(np.exp(logp[i, j]), result.pvalue, atol=1e-12)
    assert np.all(logp[:, 4] == 0) and np.all(signs[:, 4] == 0)


def test_stable_surprisal_and_correction():
    logp = np.log(np.array([[1., .5, .01, 1e-300]]))
    signs = np.array([[0, 1, -1, 1]])
    base = signed_surprisal(logp, signs, 1)
    adjusted = signed_surprisal(logp, signs, 7)
    np.testing.assert_allclose(base, -logp*signs)
    assert np.isfinite(adjusted).all()
    assert np.all(np.abs(adjusted) <= np.abs(base)+1e-12)


def test_sca_training_only_linear_projection_repeatability():
    rng = np.random.default_rng(21)
    x = rng.poisson(1., size=(80, 12)).astype(float)
    w1, a = fit_sca(x, 3, 7, iterations=2, trials=60)
    w2, b = fit_sca(x, 3, 7, iterations=2, trials=60)
    np.testing.assert_allclose(w1, w2, atol=1e-10)
    np.testing.assert_allclose(w1.T@w1, np.eye(3), atol=1e-10)
    assert a['effective_tests'] == b['effective_tests']
    heldout = rng.poisson(1., size=(8, 12))
    assert (heldout@w1).shape == (8, 3)
