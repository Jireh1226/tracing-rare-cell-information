import numpy as np
from expression_components import components


def test_zero_and_positive_edges():
    a=components(np.zeros(4),np.arange(4.))
    assert a['amplitude']==a['separation']==0 and a['zero_penalty']==-1.25
    b=components(np.arange(1.,5.),np.arange(1.,5.))
    assert b['zero_penalty']==b['separation']==0 and b['amplitude']==1.25


def test_perfect_separation_constant_positive():
    a=components([0,0,2,2],[0,0,2,2])
    assert a['amplitude']==a['zero_penalty']==0 and a['separation']==1


def test_offset_invariance_and_tiny_group():
    y=np.array([0,0,0,3.]);p=np.array([.2,.4,.1,2.])
    a,b=components(y,p),components(y,p+9)
    for k in ['variation_gain','amplitude','zero_penalty','separation']:
        np.testing.assert_allclose(a[k],b[k],atol=1e-12)
    assert a['low_support'] and a['n_positive']==1


def test_random_identity_and_nonpositive_zero_term():
    rng=np.random.default_rng(40)
    for n in [3,20,100]:
        y=rng.uniform(size=n)*(rng.random(n)<.4);p=rng.normal(size=n)
        a=components(y,p)
        assert a['identity_error']<1e-10 and a['zero_penalty']<=0
