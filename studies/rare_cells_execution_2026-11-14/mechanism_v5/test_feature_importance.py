import unittest
import numpy as np
from feature_importance import moments


class MomentTests(unittest.TestCase):
    def test_decomposition(self):
        x=np.array([[1.,2.],[3.,6.],[4.,3.],[6.,5.]])
        w=np.array([1.,2.,3.,4.]);t=np.array(['a','a','b','b'])
        r=moments(x,w,t);mu=np.average(x,axis=0,weights=w)
        np.testing.assert_allclose(r['variance'],np.average((x-mu)**2,axis=0,weights=w))
        np.testing.assert_allclose(sum(v['centered'] for v in r['bytype'].values()),r['variance'])
        np.testing.assert_allclose(sum(v['energy'] for v in r['bytype'].values()),r['energy'])

    def test_between_only(self):
        r=moments(np.array([[0.],[0.],[2.],[2.]]),np.ones(4),['a','a','b','b'])
        np.testing.assert_array_equal(r['within'],0);np.testing.assert_array_equal(r['between'],1)

    def test_scale_invariance(self):
        x=np.arange(8.).reshape(4,2);w=np.array([1.,2.,1.,2.]);t=['a','a','b','b']
        a=moments(x,w,t);b=moments(x,9*w,t)
        for key in ['energy','variance','within','between']:np.testing.assert_allclose(a[key],b[key])


if __name__=='__main__':unittest.main()
