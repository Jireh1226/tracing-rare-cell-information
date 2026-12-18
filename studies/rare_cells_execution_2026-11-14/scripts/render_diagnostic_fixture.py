"""Render clearly marked artificial plot fixtures, never biological results."""
from pathlib import Path

import matplotlib.figure

from build_raw_cache import ROOT, save_json, sha256
from plot_planned_diagnostics import render
from test_diagnostic_plots import rendering_fixture


def main():
    assert Path.cwd().resolve() == ROOT
    out = ROOT/'tmp/diagnostic_plot_fixture_v1'
    out.mkdir(exist_ok=False)
    original = matplotlib.figure.Figure.savefig

    def save_fixture(self, *args, **kwargs):
        self.suptitle('ARTIFICIAL LAYOUT CHECK: NOT STUDY RESULTS', fontsize=11, color='#8b2424')
        return original(self, *args, **kwargs)

    matplotlib.figure.Figure.savefig = save_fixture
    try:
        render(*rendering_fixture(), out)
    finally:
        matplotlib.figure.Figure.savefig = original
    save_json(out/'MANIFEST.json', {'status': 'fixture_only',
        'scope': 'Artificial values for plot layout; no study files or outcomes read.',
        'script_sha256': sha256(Path(__file__)),
        'files': {p.name: sha256(p) for p in out.iterdir() if p.is_file()}})


if __name__ == '__main__':
    main()
