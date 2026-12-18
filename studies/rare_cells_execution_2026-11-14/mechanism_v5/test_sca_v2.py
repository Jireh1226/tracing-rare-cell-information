import unittest
import numpy as np
from scipy.stats import norm
from sca_v2 import rank_statistics, neighborhood_logp, corrected, correction_from_minima, effective_tests


class NumericalTests(unittest.TestCase):
    def test_constant(self):
        ranks, var = rank_statistics(np.ones((20,3)))
        lp, sg = neighborhood_logp(ranks,var,np.array([[0,1,2],[3,4,5]]))
        np.testing.assert_array_equal(lp,0);np.testing.assert_array_equal(sg,0)

    def test_rank_formula(self):
        x=np.arange(20.)[:,None]; ranks,var=rank_statistics(x)
        lp,sg=neighborhood_logp(ranks,var,np.array([[0,1,2],[17,18,19]]))
        u=6-3*4/2;z=(u-3*17/2)/np.sqrt(3*17*21/12)
        np.testing.assert_allclose(lp,np.log(2*norm.sf(abs(z))))
        np.testing.assert_array_equal(sg[:,0],[-1,1])

    def test_sparse_ties(self):
        x=np.zeros((20000,1));x[:20]=1;ranks,var=rank_statistics(x)
        lp,sg=neighborhood_logp(ranks,var,np.array([[0,20,21,22,23,24]]))
        rank_sum=19990.5+5*9990.5;u=rank_sum-21
        z=(u-6*19994/2)/np.sqrt(6*19994*20001/12)
        np.testing.assert_allclose(lp,np.log(2*norm.sf(abs(z))),atol=1e-12)
        self.assertGreater(np.exp(lp.item()),.4)

    def test_duplicate_draws_sum(self):
        ranks,var=rank_statistics(np.arange(20.)[:,None])
        lp,_=neighborhood_logp(ranks,var,np.array([[0,0,1]]))
        z=((1+1+2)-6-3*17/2)/np.sqrt(3*17*21/12)
        np.testing.assert_allclose(lp,np.log(2*norm.sf(abs(z))))

    def test_correction(self):
        p=np.array([0.,.001,.1,.5,1.]);v=corrected(p,7)
        np.testing.assert_allclose(v,1-(1-p)**7,atol=1e-15)
        self.assertTrue(np.all(np.diff(v)>=0));self.assertTrue(np.isfinite(v).all())

    def test_exponent_regression(self):
        p=np.array([.01,.03,.1,.3]);x=-np.log1p(-p);y=-np.log1p(-np.arange(4)/4)
        self.assertEqual(correction_from_minima(p),max(1,int(np.ceil(x@y/(x@x)))))

    def test_reproducibility(self):
        ranks,var=rank_statistics(np.arange(40.).reshape(20,2))
        a=effective_tests(ranks,var,np.random.default_rng(7),trials=20)
        b=effective_tests(ranks,var,np.random.default_rng(7),trials=20)
        self.assertEqual(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])


if __name__=='__main__':unittest.main()
