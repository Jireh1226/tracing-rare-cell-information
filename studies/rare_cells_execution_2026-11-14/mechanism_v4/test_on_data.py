import numpy as np
from on_data import cca,map_scores
from decoder_controls import affine_fit


def test_orthogonal_directions_identical_codes():
    x=np.linspace(-2,2,100)[:,None]
    am,bm,a,b,s,ae,be=cca(x,2*x+3)
    np.testing.assert_allclose(s,1.,atol=1e-12)
    coef,intercept,_=affine_fit(x,2*x+3)
    assert map_scores(2*x+3,x@coef+intercept,(2*x+3).mean(0))['r2_within_group']>1-1e-12


def test_independent_codes_and_rank_loss():
    rng=np.random.default_rng(7)
    a=rng.normal(size=(20000,2));b=rng.normal(size=(20000,2))
    am,bm,aw,bw,s,ae,be=cca(a,b)
    assert s.max()<.05
    z=np.column_stack([a[:,0],2*a[:,0]])
    assert len(cca(z,z)[4])==1


def test_near_cutoff_identical_codes():
    for seed in range(30):
        rng=np.random.default_rng(seed)
        a=rng.normal(size=(300,2))*np.array([1.,1.01e-5])
        s=cca(a,a)[4]
        np.testing.assert_allclose(s,np.ones(len(s)),atol=1e-12)
