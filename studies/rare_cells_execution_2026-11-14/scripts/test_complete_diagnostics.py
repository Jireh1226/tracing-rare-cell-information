import numpy as np
from complete_diagnostics import checkpoint_record, direct_marker_dimensionality


def test_checkpoint_geometry_independent_formula():
    rng = np.random.default_rng(2026)
    W = rng.normal(size=(8, 23))
    W[:, 4] = 0
    markers = np.array([0, 4, 11, 20])
    result = checkpoint_record({'W': W}, markers)
    np.testing.assert_allclose(result['marker_D'], direct_marker_dimensionality(W, markers))
    assert result['marker_D'][1] == 0
    assert result['direct_formula_max_error'] < 1e-12


def test_checkpoint_geometry_orthogonal_and_shared():
    W = np.array([[1., 0., 1.], [0., 1., 0.]])
    result = checkpoint_record({'W': W}, np.arange(3))
    np.testing.assert_allclose(result['marker_D'], [.5, 1., .5])
