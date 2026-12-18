import numpy as np
from task_transfer import decode_coordinates
from allocation import basis


def test_factual_conversion_and_readouts():
    rng=np.random.default_rng(8)
    W=rng.normal(size=(4,11));b=rng.normal(size=11);x=rng.normal(size=(60,11))
    U=basis(W);markers=np.array([1,3,5]);coef=rng.normal(size=(4,3));bias=rng.normal(size=3)
    for model in ['linear','relu']:
        result=decode_coordinates(x@U.T,U,W,b,markers,model,coef,bias)
        wanted=x@W.T@W[:,markers]+b[markers]
        if model=='relu':wanted=np.maximum(wanted,0)
        np.testing.assert_allclose(result['original'],wanted,atol=1e-12)
        np.testing.assert_allclose(result['conditional_affine'],x@W.T@coef+bias,atol=1e-12)


def test_basis_rotation_preserves_decoding():
    rng=np.random.default_rng(4)
    W=rng.normal(size=(3,9));U=basis(W);x=rng.normal(size=(40,9))
    R=np.linalg.qr(rng.normal(size=(3,3)))[0];b=np.zeros(9);m=np.array([1,2]);c=rng.normal(size=(3,2));i=np.zeros(2)
    a=decode_coordinates(x@U.T,U,W,b,m,'relu',c,i)
    z=decode_coordinates(x@(R@U).T,R@U,W,b,m,'relu',c,i)
    for key in a:np.testing.assert_allclose(a[key],z[key],atol=1e-12)
