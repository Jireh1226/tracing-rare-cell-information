import copy

import numpy as np
import pytest

from audit_readout_provenance import predict_saved_mlp, validate_selection


def selection_fixture():
    linear = [dict(family='linear', C=float(c), validation_related_ap=.5,
                   iterations=[5], warnings=[]) for c in np.logspace(-4, 4, 9)]
    neural = [dict(family='MLP', learning_rate=lr, weight_decay=decay,
                   validation_related_ap=.5, selected_epoch=1, validation_bce=.5,
                   validation_bce_curve=[.6]+[.5]*100)
              for lr in [1e-4, 1e-3, 1e-2] for decay in [0., 1e-4, 1e-2]]
    return dict(seed=2, selection_scope='training/validation only', tuning_budget_per_family=9,
                linear=linear[0], MLP={k:v for k,v in neural[0].items() if k != 'validation_bce_curve'},
                configurations=linear+neural)


def test_selection_audit_enforces_earliest_ties_and_grid():
    selection = selection_fixture()
    assert validate_selection(selection, 2) == 0
    wrong = copy.deepcopy(selection)
    wrong['linear'] = wrong['configurations'][1]
    with pytest.raises(AssertionError):
        validate_selection(wrong, 2)
    wrong = copy.deepcopy(selection)
    wrong['configurations'][9]['selected_epoch'] = 2
    with pytest.raises(AssertionError):
        validate_selection(wrong, 2)
    wrong = copy.deepcopy(selection)
    wrong['configurations'][0]['C'] = .123
    with pytest.raises(AssertionError):
        validate_selection(wrong, 2)


def test_saved_neural_prediction_uses_biases_and_relu():
    x = np.array([[1., -1.], [-2., 3.]])
    saved = {'0.weight': np.eye(2), '0.bias': np.array([.5, -.5]),
             '2.weight': np.array([[2., -1.]]), '2.bias': np.array([.25])}
    np.testing.assert_array_equal(predict_saved_mlp(x, saved), [3.25, -2.25])
