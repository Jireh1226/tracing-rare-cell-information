import numpy as np
from allocation import comparison,basis


def test_invariance_and_self():
    rng=np.random.default_rng(3)
    W=rng.normal(size=(3,9));q=rng.normal(size=9)
    C=np.array([[2.,.2,0.],[0.,.7,.1],[0.,0.,3.]])
    r,l,lp=comparison(W,C@W,q)
    assert r['projector_distance']<1e-7
    np.testing.assert_allclose(l,lp,atol=1e-12)
    np.testing.assert_allclose(r['capture'],r['pca_capture'],atol=1e-12)
    np.testing.assert_allclose(l.sum(),3)
    assert 0<=r['capture']<=1


def test_disjoint_and_zero_contrast():
    a=np.eye(4)[:2];b=np.eye(4)[2:]
    r,l,lp=comparison(a,b,np.zeros(4))
    np.testing.assert_allclose(r['projector_distance'],2.)
    assert r['capture'] is None and r['pca_capture'] is None
    np.testing.assert_allclose(l,[1,1,0,0])


def test_rank_deficiency():
    W=np.array([[1.,0.,0.],[2.,0.,0.]])
    assert len(basis(W))==1


def test_zero_rank():
    r,l,lp=comparison(np.zeros((2,4)),np.eye(4)[:2],np.ones(4))
    assert r['cosine_min'] is None and r['capture']==0.
    np.testing.assert_allclose(r['projector_distance'],np.sqrt(2))
