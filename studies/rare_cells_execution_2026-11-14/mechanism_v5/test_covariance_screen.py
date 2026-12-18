import numpy as np
from covariance_screen import decompose,permutation


def test_exact_mixture_and_rare_intervention():
    rng=np.random.default_rng(55);m=rng.normal(size=(200,3));c=rng.normal(size=(200,7))+m[:,0,None]
    groups=np.repeat(np.arange(4),50);target=groups<2;w=np.where(target,1.5,.5)
    p=permutation(groups,12);p=np.where(target,p,np.arange(200))
    raw=decompose(m,c,groups,target,w);shuffled=decompose(m[p],c,groups,target,w)
    np.testing.assert_allclose(raw['other_within'],shuffled['other_within'],atol=1e-14)
    np.testing.assert_allclose(raw['between'],shuffled['between'],atol=1e-14)
    np.testing.assert_allclose(shuffled['total']-raw['total'],shuffled['rare_within']-raw['rare_within'],atol=1e-14)
    for g in np.unique(groups):
        ix=groups==g
        np.testing.assert_allclose(np.cov(m[ix].T),np.cov(m[p][ix].T),atol=1e-14)
