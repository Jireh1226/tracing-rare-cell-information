import unittest
import numpy as np
from named_correlation import assignments,transform


class ShuffleTests(unittest.TestCase):
    def test_marginals(self):
        x=np.arange(60.).reshape(20,3);groups=np.repeat(['a','b'],10);selected=np.arange(20)%2==0
        draws=np.array([assignments(groups,selected,np.random.default_rng(j)) for j in [4,5]])
        y=transform(x,[0,2],draws)
        np.testing.assert_array_equal(y[~selected],x[~selected]);np.testing.assert_array_equal(y[:,1],x[:,1])
        for d in ['a','b']:
            ix=selected&(groups==d)
            for j in [0,2]:np.testing.assert_array_equal(np.sort(y[ix,j]),np.sort(x[ix,j]))
        w=np.where(selected,10.,.95/.995);np.testing.assert_allclose(w@(x*x),w@(y*y))

    def test_identity_allowed(self):
        groups=np.array(['a','b']);selected=np.ones(2,bool)
        np.testing.assert_array_equal(assignments(groups,selected,np.random.default_rng(2)),[0,1])


if __name__=='__main__':unittest.main()
