import pytest
from audit_training_records import validate_history


def fixture():
    config = {'epochs': 2, 'train_shape': [11, 8], 'batch': 5}
    history = [{'epoch': i, 'train_mse': train, 'validation_mse': val}
               for i, (train, val) in enumerate([(1., 1.), (.7, .8), (.6, .8)])]
    result = {'best_epoch': 1, 'best_validation_mse': .8, 'selected_train_mse': .7,
              'final_train_mse': .6, 'steps': 6}
    return config, result, history


def test_training_audit_requires_earliest_validation_tie():
    config, result, history = fixture()
    assert validate_history(config, result, history)['selected_epoch'] == 1
    result['best_epoch'] = 2
    with pytest.raises(AssertionError):
        validate_history(config, result, history)


def test_training_audit_rejects_missing_epochs():
    config, result, history = fixture()
    with pytest.raises(AssertionError):
        validate_history(config, result, history[:-1])
