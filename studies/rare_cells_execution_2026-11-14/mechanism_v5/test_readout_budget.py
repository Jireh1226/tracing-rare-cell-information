import numpy as np
from readout_pool import balanced_order
from readout_budget import assignments
from channel_core import fit_within, sources


def test_pool_nesting_and_caps():
    donors=np.array(['a']*3+['b']*9+['c']*8)
    first=np.array([0,3,4]);remaining=np.setdiff1d(np.arange(20),first)
    added=balanced_order(remaining,donors,first,np.random.default_rng(9))
    whole=np.r_[first,added]
    assert len(set(whole))==20 and set(whole)==set(range(20))
    assert [np.sum(donors[whole[:9]]==g) for g in ['a','b','c']]==[3,3,3]
    assert np.sum(donors[whole[:15]]=='a')==3


def test_assignments_and_old_identity():
    y=np.arange(100);g=np.repeat(['a','b'],50)
    old={'j0_role0':np.tile(np.arange(100),(10,1))}
    assert assignments(y,g,0,0,0,'n100',old) is old['j0_role0']
    a=assignments(y,g,0,0,0,'n250',old)
    np.testing.assert_array_equal(a,assignments(y,g,0,0,0,'n250',old))
    assert (g[a]==g[None,:]).all()


def test_scalar_fit_matches_multioutput_and_source_mean():
    rng=np.random.default_rng(122);z=rng.normal(size=(100,8));y=rng.normal(size=(100,3))
    g=np.repeat(np.arange(4),25);q=rng.normal(size=8)*.1
    b,i,_=fit_within(z,y,g);bs,is_,_=fit_within(z,y[:,1],g)
    np.testing.assert_allclose(bs[:,0],b[:,1],atol=1e-12)
    np.testing.assert_allclose(is_[0],i[1],atol=1e-12)
    c=z-y[:,1,None]*q
    corners,_=sources(z,y[:,1],q,c.mean(0),y[:,1].mean())
    np.testing.assert_allclose(corners['both'],z,atol=1e-12)
