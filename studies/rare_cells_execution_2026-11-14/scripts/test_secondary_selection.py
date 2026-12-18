import json
import numpy as np
import run_secondary_selection as secondary
from reencoding import fit_reencoder


def test_complete_secondary_bundle_on_cpu(tmp_path, monkeypatch):
    def cpu_fitter(*args, **kwargs):
        return fit_reencoder(*args, **kwargs, device='cpu')
    monkeypatch.setattr(secondary, 'fit_reencoder', cpu_fitter)
    rng = np.random.default_rng(19)
    x = rng.normal(size=(180, 8)).astype(np.float32)
    labels = x[:, 0] > 0
    related = np.ones(180, dtype=bool)
    folder = tmp_path/'bundle'
    result = secondary.fit_bundle(x, labels, related, np.arange(100),
        np.arange(100, 130), np.arange(130, 160), 0, 8, folder)
    assert set(result['arms']) == {'sparse', 'dense', 'random_sparse', 'random_dense'}
    for arm, record in result['arms'].items():
        scores = np.load(folder/record['score_file'])['scores']
        assert scores.shape == (180,) and np.isfinite(scores).all()
        tried = 0
        for candidate in record['candidates']:
            fit = json.loads((folder/candidate['classifier_folder']/'selection.json').read_text())
            tried += len(fit['configurations'])
        assert tried == 9
