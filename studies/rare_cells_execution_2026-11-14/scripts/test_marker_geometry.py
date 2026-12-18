import numpy as np
from marker_geometry_details import cosine_matrix


def test_cosines_distinguish_norm_change_from_angle_change():
    W = np.array([[1., 1., 0.], [0., 1., 0.]])
    scaled = W.copy()
    scaled[:, 0] *= .001
    before, norms = cosine_matrix(W, np.arange(3))
    after, shrunk = cosine_matrix(scaled, np.arange(3))
    np.testing.assert_allclose(before, after, equal_nan=True)
    assert np.isnan(before[2]).all()
    np.testing.assert_allclose(shrunk[0], norms[0]*.001)
