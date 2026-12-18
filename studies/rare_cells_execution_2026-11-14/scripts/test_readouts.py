import numpy as np
from readouts import scaled_features,ap_with_null


def test_scaler_uses_only_training_rows():
    x = np.arange(60,dtype=float).reshape(20,3)
    rows = np.arange(8)
    a,mu,sd = scaled_features(x,rows)
    x[8:] = -1e6
    b,mu2,sd2 = scaled_features(x,rows)
    np.testing.assert_array_equal(mu,mu2)
    np.testing.assert_array_equal(sd,sd2)
    np.testing.assert_array_equal(a[rows],b[rows])
    np.testing.assert_allclose(a[rows].mean(0),0,atol=1e-7)


def test_shuffle_reference_deterministic_and_preserves_counts():
    y = np.array([0]*80+[1]*20)
    scores = np.linspace(0,1,100)
    a = ap_with_null(y,scores,412)
    b = ap_with_null(y,scores,412)
    assert a==b
    np.testing.assert_allclose(a['AP'],1,atol=1e-14)
    assert a['positives']==20
    assert a['AP_minus_shuffle']>.5
