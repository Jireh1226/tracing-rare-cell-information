import numpy as np
from readout_geometry import factorize,split_change,marker_excluded,affine_fit,basis


def test_factorization_invariances():
    rng=np.random.default_rng(7);W=rng.normal(size=(4,20));a=factorize(W)
    R=np.linalg.qr(rng.normal(size=(4,4)))[0]
    for B in [3*W,R@W]:
        b=factorize(B)
        for key in ['D','leverage','spectral_factor']:np.testing.assert_allclose(a[key],b[key],atol=1e-12)
    q=basis(W);b=factorize(q);np.testing.assert_allclose(b['D'],b['leverage'],atol=1e-12)


def test_change_decomposition():
    rng=np.random.default_rng(8)
    a=factorize(rng.normal(size=(4,20)));b=factorize(rng.normal(size=(4,20)))
    x,y=split_change(a['leverage'],a['spectral_factor'],b['leverage'],b['spectral_factor'])
    np.testing.assert_allclose(x+y,b['D']-a['D'],atol=1e-12)


def test_zero_columns_and_zero_rank():
    W=np.array([[1.,0.,0.],[0.,2.,0.]])
    a=factorize(W);assert a['D'][2]==a['leverage'][2]==a['spectral_factor'][2]==0
    a=factorize(np.zeros((2,3)))
    for key in ['D','leverage','spectral_factor']:np.testing.assert_array_equal(a[key],np.zeros(3))


def test_independent_and_correlated_context():
    rng=np.random.default_rng(2);x=rng.normal(size=(20000,3));W=np.eye(3)
    z=marker_excluded(x@W.T,x[:,0],W[:,0]);c,b,_=affine_fit(z[:10000],x[:10000,:1])
    assert np.mean((z[10000:]@c+b-x[10000:,:1])**2)>.9
    x[:,1]=x[:,0];z=marker_excluded(x@W.T,x[:,0],W[:,0]);c,b,_=affine_fit(z[:10000],x[:10000,:1])
    assert np.mean((z[10000:]@c+b-x[10000:,:1])**2)<1e-20


def test_readout_rotation():
    rng=np.random.default_rng(1);x=rng.normal(size=(100,5));y=rng.normal(size=(100,2));t=rng.normal(size=(20,5))
    r=np.linalg.qr(rng.normal(size=(5,5)))[0];c,b,_=affine_fit(x,y);cc,bb,_=affine_fit(x@r,y)
    np.testing.assert_allclose(t@c+b,t@r@cc+bb,atol=1e-12)
