import unittest
import numpy as np
import pandas as pd
from score_named_correlation import altered,evaluation_draws,panels,metric


class ScoringTests(unittest.TestCase):
    def test_code_transformation(self):
        rng=np.random.default_rng(72);x=rng.normal(size=(20,9));Q=rng.normal(size=(3,9));markers=np.array([1,3,5,7]);positions=[0,2];indices=[1,5]
        draws=np.array([rng.permutation(20),rng.permutation(20)])
        z,y=altered(x@Q.T,x[:,markers],Q,positions,indices,draws)
        xx=x.copy()
        for j,k in enumerate(indices):xx[:,k]=x[draws[j],k]
        np.testing.assert_allclose(z,xx@Q.T,atol=1e-12);np.testing.assert_array_equal(y,xx[:,markers])

    def test_streams_and_marginals(self):
        groups=np.repeat(['a','b'],10);a=evaluation_draws(groups,0,0,0);b=evaluation_draws(groups,0,0,1)
        self.assertEqual(a.shape,(10,2,20));self.assertFalse(np.array_equal(a,b))
        for row in a.reshape(-1,20):
            np.testing.assert_array_equal(np.sort(row[:10]),np.arange(10));np.testing.assert_array_equal(np.sort(row[10:]),np.arange(10,20))

    def test_fold_repetition_aggregation(self):
        rows=[]
        for f,donors in [(0,['a','b']),(1,['c'])]:
            for d in donors:
                for rep in range(10):
                    for gene in ['CLEC10A','CD1C','OTHER']:
                        rows.append(dict(seed=0,fold=f,donor=d,gene=gene,rep=rep,value=f*10+rep))
        raw=pd.DataFrame(rows);perrep=panels(raw,['seed','rep'],['value'],'donor')
        self.assertFalse(perrep.duplicated(['seed','rep','gene']).any())
        means=raw.groupby(['seed','gene','donor'],as_index=False).value.mean()
        expected=panels(means,['seed'],['value'],'donor').sort_values('gene')
        actual=perrep.groupby(['seed','gene'],as_index=False).value.mean().sort_values('gene')
        np.testing.assert_allclose(actual.value,expected.value)
        np.testing.assert_allclose(expected.value,10/3+4.5)

    def test_constant_metric_undefined(self):
        r=metric(np.ones(5),np.zeros(5),np.ones(5))
        self.assertTrue(np.isnan(r['variation_skill']));self.assertTrue(np.isnan(r['centered_r2']))


if __name__=='__main__':unittest.main()
