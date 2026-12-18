"""Regenerate the core report in private scratch and compare saved outputs.

This uses completed analysis arrays only. Original reports and scientific code
are not overwritten. No model is trained or selected.
"""
import contextlib
import io
import json
import os
import shutil
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np

from build_raw_cache import ROOT, save_json, sha256
import summarize_results as report


TEXT_OUTPUTS = ['SUMMARY.json', 'seed_summaries.csv', 'donor_summaries.csv', 'RESULTS.md']


def main():
    assert Path.cwd().resolve() == ROOT
    original = ROOT/'results/analysis_v1'
    source = original/'RESULTS.json'
    assert json.loads(source.read_text())['status'] == 'complete'
    audit_path = ROOT/'results/report_reproduction_v1.json'
    assert not audit_path.exists()
    files = ['RESULTS.json', *TEXT_OUTPUTS, 'main_figure.png', 'main_figure.pdf']
    before = {name: sha256(original/name) for name in files}
    scratch = ROOT/'tmp/report_reproduction_v1'
    scratch.mkdir(parents=True, exist_ok=False)
    target = scratch/'results/analysis_v1'
    target.mkdir(parents=True)
    shutil.copy2(source, target/'RESULTS.json')
    previous_root, previous_cwd = report.ROOT, Path.cwd()
    try:
        report.ROOT = scratch
        os.chdir(scratch)
        with contextlib.redirect_stdout(io.StringIO()):
            report.main()
    finally:
        report.ROOT = previous_root
        os.chdir(previous_cwd)
    for name in TEXT_OUTPUTS:
        assert before[name] == sha256(target/name), f'Regenerated output differs: {name}'
    np.testing.assert_array_equal(mpimg.imread(original/'main_figure.png'),
                                  mpimg.imread(target/'main_figure.png'))
    assert before == {name: sha256(original/name) for name in files}
    save_json(audit_path, {'status': 'passed', 'scope': 'Core report regeneration from saved arrays only',
        'original_files_unchanged': before, 'text_outputs_byte_identical': TEXT_OUTPUTS,
        'PNG_pixels_identical': True,
        'PDF_note': 'Regenerated; byte equality not required because creation metadata varies.',
        'scratch_outputs': str(target.relative_to(ROOT)),
        'summary_script_sha256': sha256(Path(report.__file__)),
        'audit_script_sha256': sha256(Path(__file__))})
    print(json.dumps({'report_reproduction': 'passed', 'text_outputs': len(TEXT_OUTPUTS),
                      'PNG_pixels_identical': True, 'originals_unchanged': True}))


if __name__ == '__main__':
    main()
