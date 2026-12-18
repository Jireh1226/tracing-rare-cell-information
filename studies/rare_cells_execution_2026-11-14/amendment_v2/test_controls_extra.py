import numpy as np

from decoder_controls import affine_fit,analytical
from run_synthetic import generated
from integrate_results import ci


def test_affine_recovery_and_weighted_normal_equations():
    rng=np.random.default_rng(81);z=rng.normal(size=(100,4));truth=rng.normal(size=(4,3));bias=np.array([1.,2.,3.])
    y=z@truth+bias;weights=rng.uniform(.1,2,100)
    c,b,info=affine_fit(z,y,weights)
    np.testing.assert_allclose(c,truth,atol=1e-12);np.testing.assert_allclose(b,bias,atol=1e-12)


def test_affine_counterexample_and_nonlinear_positive_control():
    x=analytical()
    assert max(x[2]['affine_mse'])<1e-20
    assert min(x[1]['affine_mse'])>.005 and max(x[1]['relu_mse'])<1e-20


def test_synthetic_matched_marginals():
    i,c=generated(4,'matched_marginals'),generated(4,'correlated')
    for split in ['low','high','validation','test']:
        for j in [0,1,2]:np.testing.assert_array_equal(np.sort(i[split][:,j]),np.sort(c[split][:,j]))
        np.testing.assert_array_equal(i[split][:,3:],c[split][:,3:])


def test_interval_constant_difference():
    result=ci(np.ones(5)*.3)
    np.testing.assert_allclose([result['mean'],result['lower'],result['upper']],.3)
