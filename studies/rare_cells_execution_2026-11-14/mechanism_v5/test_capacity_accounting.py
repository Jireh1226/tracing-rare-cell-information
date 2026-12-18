import unittest
import numpy as np
import pandas as pd
from capacity_accounting import account,aggregate_components


class CapacityTests(unittest.TestCase):
    def test_equal_leverage_different_noise(self):
        q=np.array([np.sqrt(.2)])
        a=account(q,np.array([[.8]]),1.)
        b=account(q,np.array([[80.]]),1.)
        self.assertAlmostEqual(a['capacity'],.2)
        self.assertAlmostEqual(b['capacity'],.2/80.2)
        self.assertAlmostEqual(a['p'],b['p'])

    def test_rotation_and_odds(self):
        rng=np.random.default_rng(17);C=rng.normal(size=(4,7));C=C@C.T
        q=rng.normal(size=4);q=q/np.linalg.norm(q)*.3
        O=np.linalg.qr(rng.normal(size=(4,4)))[0]
        a=account(q,C,.4);b=account(O@q,O@C@O.T,.4)
        for key in ['capacity','p','tau2','eta','log_odds']:
            self.assertAlmostEqual(a[key],b[key],places=10)
        self.assertAlmostEqual(a['log_odds'],a['logit_p']+np.log(.4)-a['log_eta'])

    def test_column_scaling_identity(self):
        rng=np.random.default_rng(18);Q=np.linalg.svd(rng.normal(size=(3,9)),full_matrices=False)[2]
        variance=np.linspace(.3,1.2,9);j=0;q=Q[:,j];p=q@q;pstar=.4
        k=np.sqrt(pstar*(1-p)/(p*(1-pstar)))
        other=np.arange(1,9);C=(Q[:,other]*variance[other])@Q[:,other].T
        a=account(q,C,variance[j]);H=Q.copy();H[:,j]*=k
        values,vectors=np.linalg.eigh(H@H.T);L=(vectors/np.sqrt(values))@vectors.T
        b=account(L@H[:,j],L@C@L.T,variance[j])
        self.assertAlmostEqual(b['p'],pstar)
        self.assertAlmostEqual(b['eta'],a['eta'])
        self.assertAlmostEqual(b['log_odds']-a['log_odds'],2*np.log(k))

    def test_boundaries(self):
        self.assertEqual(account(np.array([0.]),np.eye(1),1.)['boundary'],'zero_column')
        self.assertEqual(account(np.array([.2]),np.eye(1),0.)['boundary'],'zero_variance')
        self.assertEqual(account(np.array([1.]),np.zeros((1,1)),1.)['boundary'],'unit_leverage')
        self.assertEqual(account(np.array([.2]),np.zeros((1,1)),1.)['boundary'],'zero_context_residual')

    def test_undefined_donor_not_dropped(self):
        g=pd.DataFrame(dict(donor=list(range(8)),defined=[True]*8,capacity_change=[.1]*8,
            allocation_log_change=[.1]*8,context_log_change=[.2]*8,log_odds_change=[.3]*8))
        self.assertAlmostEqual(aggregate_components(g)['capacity_change'],.1)
        g.loc[0,'capacity_change']=np.nan;g.loc[0,'defined']=False
        result=aggregate_components(g)
        self.assertFalse(result['defined_capacity'])
        self.assertTrue(np.isnan(result['capacity_change']))
        self.assertTrue(np.isnan(result['log_odds_change']))


if __name__=='__main__':unittest.main()
