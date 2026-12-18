import numpy as np
from partial_correlation import generated,permutation,validate


def test_partial_correlation_marginals_and_pairing():
    assert validate()['marginals']
    low=generated(3,.5)['low']
    high=generated(3,.5)['high']
    for j in [1,2]:
        p=permutation(len(low),730000+300+j,.5)
        np.testing.assert_array_equal(low[:,j],low[p,0])
        np.testing.assert_array_equal(high[:,j],high[p,0])


def test_partial_permutation_preserves_bijection_and_nested_fixed_rows():
    previous=set()
    for fraction in [.25,.5,.75]:
        p=permutation(2400,731,.0 if fraction==0 else fraction)
        np.testing.assert_array_equal(np.sort(p),np.arange(2400))
        # The designated fixed set is nested. Random fixed points can appear
        # in the shuffled portion, so do not require accidental ones to nest.
        order=np.random.default_rng(731).permutation(2400)
        fixed=set(order[:round(2400*fraction)])
        assert previous<=fixed
        assert all(p[j]==j for j in fixed)
        previous=fixed
