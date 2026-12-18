import pytest

from build_raw_cache import sha256
from run_secondary_selection import sca_is_eligible


def test_completed_fit_cannot_override_numerical_hold(tmp_path):
    # A hold also works before the fit file is available.
    assert not sca_is_eligible({'status': 'complete'},
        {'status': 'held_for_numerical_review'}, tmp_path/'not_needed.json')


def test_validated_fit_requires_exact_digest(tmp_path):
    path = tmp_path/'summary.json'
    path.write_text('{"status":"complete"}')
    validity = {'status': 'validated', 'fit_summary_sha256': sha256(path)}
    assert sca_is_eligible({'status': 'complete'}, validity, path)
    with pytest.raises(AssertionError):
        sca_is_eligible({'status': 'complete'}, dict(validity, fit_summary_sha256='bad'), path)
    with pytest.raises(AssertionError):
        sca_is_eligible({'status': 'complete'}, {'status': 'complete'}, path)
