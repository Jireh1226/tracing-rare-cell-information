import numpy as np
from scipy import sparse
from prepare_data import normalize,dispersion_scores


def test_normalization_matches_dense_and_preserves_zeros():
    raw = np.array([[0,2,8],[1,0,3],[4,5,0]],dtype=np.int32)
    got = normalize(sparse.csr_matrix(raw)).toarray()
    np.testing.assert_allclose(got,raw/raw.sum(1)[:,None]*10000)
    np.testing.assert_array_equal(got==0,raw==0)
    np.testing.assert_allclose(got.sum(1),10000)


def test_dispersion_moments_match_dense():
    rng = np.random.default_rng(5)
    raw = rng.poisson(np.geomspace(.01,40,100),size=(300,100))
    norm = normalize(sparse.csr_matrix(raw))
    _,means,var = dispersion_scores(norm)
    dense = norm.toarray()
    np.testing.assert_allclose(means,dense.mean(0),atol=1e-10)
    np.testing.assert_allclose(var,dense.var(0,ddof=1),atol=1e-8)


def test_heldout_changes_do_not_enter_statistics():
    rng = np.random.default_rng(9)
    raw = rng.poisson(np.geomspace(.1,20,100),size=(300,100))
    split = np.arange(200)
    first = dispersion_scores(normalize(sparse.csr_matrix(raw))[split])
    raw[200:] = rng.poisson(100,size=(100,100))
    second = dispersion_scores(normalize(sparse.csr_matrix(raw))[split])
    for a,b in zip(first,second):
        np.testing.assert_array_equal(a,b)
