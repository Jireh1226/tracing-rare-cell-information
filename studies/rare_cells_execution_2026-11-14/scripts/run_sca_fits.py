"""CPU-only secondary compressor fits after the outcome-blind timing gate."""
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from build_raw_cache import ROOT, save_json, sha256
from sca_reference import fit_sca


def main():
    assert Path.cwd().resolve() == ROOT and ROOT.stat().st_uid == os.getuid()
    out = ROOT / 'results/sca_fits_v1'
    out.mkdir(exist_ok=False)
    gate_path = ROOT / 'results/sca_timing_v1/SUMMARY.json'
    gate = json.loads(gate_path.read_text())
    assert gate['status'] == 'passed' and not gate['classification_outcomes_observed']
    gate_spec = json.loads((gate_path.parent/'spec.json').read_text())
    assert gate_spec['implementation_sha256'] == sha256(ROOT/'scripts/sca_reference.py')
    assert gate_spec['note_sha256'] == sha256(ROOT/'docs/SCA_IMPLEMENTATION_NOTE.md')
    lock = {p: sha256(ROOT/p) for p in ['scripts/sca_reference.py', 'scripts/run_sca_fits.py',
                                      'docs/SCA_IMPLEMENTATION_NOTE.md']}
    save_json(out/'lock.json', lock)
    selection_path = ROOT / 'results/width_selection_v1/SUMMARY.json'
    deadline = time.monotonic()+2*3600
    while not selection_path.exists():
        if time.monotonic() > deadline:
            raise RuntimeError('Width selection unavailable; no SCA grid started')
        time.sleep(30)
    selected = json.loads(selection_path.read_text())
    assert selected['status'] == 'passed'
    records = []
    cpu_used = sum(r['cpu_seconds'] for r in gate['records'])
    for fold in range(3):
        data = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(data/'expression_log1p.npz')
        widths = selected['folds'][fold]['selected_widths']
        for seed in range(5):
            sample_path = data/f'samples_seed_{seed}.npz'
            samples = np.load(sample_path)
            for condition in ['high', 'low']:
                x = matrix[samples[condition]].toarray()
                for role, width in zip(['primary', 'sensitivity'], widths):
                    if cpu_used > 4*3600:
                        save_json(out/'SUMMARY.json', {'status': 'compute_cap_reached_before_readouts',
                            'records': records, 'cpu_seconds': cpu_used})
                        return
                    for relative, digest in lock.items():
                        assert sha256(ROOT/relative) == digest
                    name = f'f{fold}_s{seed}_d{width}_{condition}_sca'
                    folder = out/name
                    folder.mkdir(exist_ok=False)
                    if fold == 0 and seed == 0 and condition == 'low':
                        assert sha256(sample_path) == gate_spec['sample_sha256']
                        prior = next(r for r in gate['records'] if r['width'] == width)
                        source = gate_path.parent/f'loadings_d{width}.npz'
                        assert sha256(source) == prior['loadings_sha256']
                        loadings = np.load(source)['loadings']
                        details = dict(prior, reused_timing_fit=True)
                    else:
                        loadings, details = fit_sca(x, width, seed)
                        cpu_used += details['cpu_seconds']
                    np.testing.assert_allclose(loadings.T@loadings, np.eye(width), atol=1e-8)
                    np.savez_compressed(folder/'loadings.npz', loadings=loadings)
                    record = {'fold': fold, 'seed': seed, 'width': width, 'width_role': role,
                              'condition': condition, 'folder': str(folder.relative_to(ROOT)),
                              'loadings_sha256': sha256(folder/'loadings.npz'),
                              'sample_sha256': sha256(sample_path), **details}
                    # The exponent is an empirical correction, not a literal
                    # count of independent genes. Flag its scale without tuning.
                    record['effective_tests_exceeds_gene_count'] = details['effective_tests'] > x.shape[1]
                    save_json(folder/'fit.json', record)
                    records.append(record)
                    save_json(out/'progress.json', {'completed': len(records), 'planned': 60,
                                                   'cpu_seconds': cpu_used, 'last_run': name})
                    print(json.dumps({'sca_completed': len(records), 'run': name,
                                      'cpu_seconds_total': cpu_used}), flush=True)
    save_json(out/'SUMMARY.json', {'status': 'complete', 'records': records, 'cpu_seconds': cpu_used,
        'width_selection_sha256': sha256(selection_path), 'timing_gate_sha256': sha256(gate_path),
        'lock': lock, 'scope': 'training expression only; no readout/test outcomes'})


if __name__ == '__main__':
    main()
