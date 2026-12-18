import unittest
import numpy as np
from sca_v2_fit import fit_sca


class IntegrationTests(unittest.TestCase):
    def test_tied_rows(self):
        rng=np.random.default_rng(332)
        x=rng.poisson(1.2,size=(60,10)).astype(float);x[1]=x[0];x[3]=x[2]
        a,info=fit_sca(x,2,4,iterations=2)
        b,other=fit_sca(x,2,4,iterations=2)
        np.testing.assert_allclose(a,b,atol=1e-12)
        np.testing.assert_allclose(a.T@a,np.eye(2),atol=1e-10)
        self.assertTrue(np.isfinite(a).all());self.assertEqual(len(info['history']),2)

    def test_degenerate_rejected(self):
        with self.assertRaises(AssertionError):fit_sca(np.ones((40,8)),2,4,iterations=1)


if __name__=='__main__':unittest.main()
