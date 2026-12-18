import json

import numpy as np
import pytest

from complete_cpu_fit_manifest import pca_record
from study_core import weighted_pca


@pytest.mark.parametrize('weighted', [False, True])
def test_pca_metadata_is_json_native_and_matches_original(weighted):
    x = np.random.default_rng(7).normal(size=(23,6)).astype(np.float32)
    weights = np.where(np.arange(23)<3, 2., .85) if weighted else None
    Wplus, _, eigenvalues, lossplus = weighted_pca(x, 3, weights)
    W = Wplus[:2]
    mean = np.average(x.astype(float), axis=0, weights=weights)
    reference = {'W': W, 'b': mean-(mean@W.T)@W, 'eigenvalues': eigenvalues}
    expected = lossplus+eigenvalues[-1]/x.shape[1]
    result = {'final_train_mse': expected+.02, 'selected_train_mse': expected+.03}
    record = pca_record(x, weights, reference, result)
    assert type(record['optimization_warning']) is bool
    json.dumps(record)
    np.testing.assert_allclose(record['train_mse'], expected, atol=1e-12, rtol=0)


def test_corrupt_reference_is_rejected():
    x = np.random.default_rng(8).normal(size=(20,5))
    reference = {'W': np.ones((2,5)), 'b': np.zeros(5), 'eigenvalues': [3.,2.,1.]}
    with pytest.raises(AssertionError):
        pca_record(x, None, reference, {'final_train_mse':1., 'selected_train_mse':1.})
