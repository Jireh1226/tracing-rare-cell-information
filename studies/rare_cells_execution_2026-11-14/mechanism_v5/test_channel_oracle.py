import numpy as np
from channel_oracle import oracle


def test_finite_cartesian_product_non_gaussian_singular():
    # Five empirical contexts crossed with four zero-inflated marker values.
    context=np.array([[0.,0.,0.],[1.,1.,2.],[3.,2.,4.],[-2.,1.,2.],[1.,-1.,-2.]])
    marker=np.array([0.,0.,1.,4.]);q=np.array([.3,0,0])
    c=np.repeat(context,len(marker),axis=0);r=np.tile(marker,len(context));z=c+r[:,None]*q
    result=oracle(z,r,q)
    design=np.column_stack([np.ones(len(z)),z]);beta=np.linalg.lstsq(design,r,rcond=None)[0]
    expected=1-np.var(r-design@beta)/np.var(r)
    np.testing.assert_allclose(result['oracle_r2'],expected,atol=1e-12)
    assert oracle(z,r,np.zeros(3))['oracle_r2']==0
    assert np.isnan(oracle(z,np.zeros(len(r)),q)['oracle_r2'])
