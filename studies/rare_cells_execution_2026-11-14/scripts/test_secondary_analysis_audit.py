import pytest

from audit_secondary_analysis import check_interval


def test_constant_interval():
    check_interval([.5]*5, {'mean': .5, 'low': .5, 'high': .5})


def test_rejects_wrong_interval():
    with pytest.raises(AssertionError):
        check_interval([.5]*5, {'mean': .5, 'low': .4, 'high': .6})
