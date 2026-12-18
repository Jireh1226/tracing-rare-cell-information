import pytest

from collect_compute_summary import duration_summary, elapsed_seconds


def test_fit_wall_sum_is_not_elapsed_time():
    result = duration_summary([10, 30, 20])
    assert result == {'count': 3, 'sum_fit_wall_seconds': 60.,
                      'median_fit_wall_seconds': 20.,
                      'min_fit_wall_seconds': 10., 'max_fit_wall_seconds': 30.}
    assert elapsed_seconds('2026-11-14T23:00:00+00:00',
                           '2026-11-15T00:00:00+00:00') == 3600


def test_invalid_durations_are_not_reported():
    for values in [[], [float('nan')], [float('inf')], [-1]]:
        with pytest.raises(ValueError):
            duration_summary(values)
    with pytest.raises(ValueError):
        elapsed_seconds('2026-11-15T00:00:00+00:00', '2026-11-14T23:00:00+00:00')
