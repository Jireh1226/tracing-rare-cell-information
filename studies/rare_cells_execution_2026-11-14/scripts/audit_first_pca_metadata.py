"""Validate the metadata repair on one saved real baseline, without mutation."""
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from build_raw_cache import ROOT, save_json, sha256
from complete_cpu_fit_manifest import pca_record


def main():
    assert Path.cwd().resolve() == ROOT
    destination = ROOT/'results/first_PCA_metadata_audit_v1.json'
    assert not destination.exists()
    run = ROOT/'results/main_fits_v1/f0_s0_d8_high_linear'
    data = ROOT/'data/processed/fold_0'
    rows = np.load(data/'samples_seed_0.npz')['high']
    x = sparse.load_npz(data/'expression_log1p.npz')[rows].toarray()
    path = run/'pca_reference.npz'
    before = sha256(path)
    reference = np.load(path)
    result = json.loads((run/'result.json').read_text())
    record = pca_record(x, None, reference, result)
    json.dumps(record)
    assert sha256(path) == before and not (run/'pca_check.json').exists()
    report = {'status': 'passed', 'PCA_reference_unchanged': True,
        'PCA_reference_sha256': before, 'metadata': record,
        'scope': 'saved training baseline only; canonical metadata remains deferred until all original jobs exit',
        'repair_code_sha256': sha256(ROOT/'scripts/complete_cpu_fit_manifest.py')}
    save_json(destination, report)
    print(json.dumps({'status': 'passed', 'direct_reference_mse': record['direct_saved_PCA_mse'],
        'eigenvalue_identity_mse': record['train_mse'],
        'warning_is_native_bool': type(record['optimization_warning']) is bool}), flush=True)


if __name__ == '__main__':
    main()
