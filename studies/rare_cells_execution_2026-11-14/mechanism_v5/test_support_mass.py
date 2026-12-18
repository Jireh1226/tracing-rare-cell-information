import numpy as np
from support_mass import make_rows,weights


def test_support_and_mass_controls():
    labels=np.array(['background']*20000+['cDC2']*2000)
    donors=np.array(['a']*10000+['b']*10000+['a']*1000+['b']*1000)
    low=np.r_[np.arange(19900),np.arange(20000,20050),np.arange(21000,21050)]
    high=np.r_[np.arange(19000),np.arange(20000,20500),np.arange(21000,21500)]
    rr,_=make_rows(low,high,np.arange(22000),labels,donors,17)
    np.testing.assert_array_equal(rr[100][:19000],rr[1000][:19000])
    np.testing.assert_array_equal(donors[rr[100]],donors[rr[1000]])
    assert set(rr[100])<=set(rr[1000])
    for mass in [.005,.05]:
        w=weights(mass)
        np.testing.assert_allclose(w[labels[rr[100]]=='cDC2'].sum()/w.sum(),mass,atol=1e-7)
        np.testing.assert_allclose(w.mean(),1,atol=2e-7)
