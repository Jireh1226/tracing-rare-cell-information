import copy

import pytest

from audit_aggregation import aggregate, ci, direction, same_ci


def test_seed_interval_and_boundary_rule():
    a = ci([1, 2, 3, 4, 5])
    assert a["mean"] == 3
    assert a["low"] == pytest.approx(1.0367568385)
    assert direction(a) == "supported"
    assert direction(ci([-2, -1, 0, 1, 2])) == "unresolved"
    changed = copy.deepcopy(a)
    changed["seeds"][0] += .01
    with pytest.raises(AssertionError):
        same_ci(changed, a)


def test_retention_is_donor_equal_mean_of_ratios():
    records = []
    for fold, donors in enumerate(((0, 1, 2), (3, 4), (5, 6, 7))):
        values = {}
        for d in donors:
            baseline, error = d+1., 1.
            values[str(d)] = {"errors": {"target": {"marker_mse": error,
                "mean_predictor_mse": baseline, "retention_score": 1-error/baseline}},
                "identification": {"mlp": {"AP": .8, "shuffle_mean_AP": .2,
                    "AP_minus_shuffle": .6}, "linear": {"AP": .7}}}
        records.append({"fold": fold, "geometry": {"A": fold+.1}, "donors": values})
    result = aggregate(records)
    assert result["retention_score"] == pytest.approx(sum(1-1/(d+1) for d in range(8))/8)
    assert result["retention_score"] != pytest.approx(1-1/4.5)
    assert result["A"] == pytest.approx(1.1)
    broken = copy.deepcopy(records)
    broken[0]["donors"]["0"]["errors"]["target"]["retention_score"] = .1
    with pytest.raises(AssertionError):
        aggregate(broken)
