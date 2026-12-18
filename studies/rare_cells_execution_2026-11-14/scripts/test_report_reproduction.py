import json

from test_summary_logic import run_fixture
import verify_report_reproduction as audit


def test_reproduction_preserves_originals_and_matches_report(tmp_path, monkeypatch):
    run_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(audit, 'ROOT', tmp_path)
    audit.main()
    result = json.loads((tmp_path/'results/report_reproduction_v1.json').read_text())
    assert result['status'] == 'passed' and result['PNG_pixels_identical']
    assert len(result['text_outputs_byte_identical']) == 4
