"""Verify completed secondary compressor artifacts without scoring labels."""
import json
from itertools import product
from pathlib import Path

import numpy as np

from build_raw_cache import ROOT, save_json, sha256


def main():
    assert Path.cwd().resolve() == ROOT
    source = ROOT/'results/sca_fits_v1/SUMMARY.json'
    fitted = json.loads(source.read_text())
    assert fitted['status'] == 'complete'
    target = ROOT/'results/sca_artifact_audit_v1.json'
    if target.exists():
        raise RuntimeError('Audit already exists; preserve it')
    selection_path = ROOT/'results/width_selection_v1/SUMMARY.json'
    assert sha256(selection_path) == fitted['width_selection_sha256']
    selected = json.loads(selection_path.read_text())
    for relative, digest in fitted['lock'].items():
        assert sha256(ROOT/relative) == digest
    expected = set(product(range(3), range(5), ['high', 'low'], ['primary', 'sensitivity']))
    seen, records = set(), []
    for record in fitted['records']:
        key = (record['fold'], record['seed'], record['condition'], record['width_role'])
        assert key not in seen
        seen.add(key)
        role = 0 if record['width_role'] == 'primary' else 1
        assert record['width'] == selected['folds'][record['fold']]['selected_widths'][role]
        folder = (ROOT/record['folder']).resolve()
        assert folder.is_relative_to(ROOT)
        path = folder/'loadings.npz'
        assert sha256(path) == record['loadings_sha256']
        saved_record = json.loads((folder/'fit.json').read_text())
        assert saved_record == record
        sample = ROOT/f'data/processed/fold_{record["fold"]}/samples_seed_{record["seed"]}.npz'
        assert sha256(sample) == record['sample_sha256']
        loadings = np.load(path)['loadings']
        assert loadings.shape == (2000, record['width']) and np.isfinite(loadings).all()
        gram_error = float(np.max(np.abs(loadings.T@loadings-np.eye(record['width']))))
        assert gram_error < 1e-8
        assert record['iterations'] == len(record['history']) == 3
        assert record['neighborhood_size'] == 6 and record['neighbors_excluding_self'] == 5
        assert record['correction_trials'] == 1000 and record['effective_tests'] >= 1
        final_eigenvalues = np.asarray(record['history'][-1]['eigenvalues'])
        assert len(final_eigenvalues) == record['width']
        assert np.isfinite(final_eigenvalues).all() and np.all(np.diff(final_eigenvalues) <= 1e-10)
        records.append({'fold': record['fold'], 'seed': record['seed'], 'condition': record['condition'],
            'width_role': record['width_role'], 'width': record['width'],
            'orthonormality_max_error': gram_error, 'effective_tests': record['effective_tests'],
            'smallest_retained_surprisal_eigenvalue': float(final_eigenvalues[-1]),
            'effective_tests_exceeds_gene_count': record['effective_tests'] > 2000})
    assert seen == expected and len(records) == 60
    assert fitted['cpu_seconds'] <= 4*3600
    save_json(target, {'status': 'passed', 'fit_count': len(records), 'records': records,
        'cpu_seconds': fitted['cpu_seconds'], 'source_sha256': sha256(source),
        'script_sha256': sha256(Path(__file__)), 'classification_outcomes_observed': False,
        'scope': 'artifact integrity and fixed-design coverage, not SCA accuracy or exact author-code parity'})
    print(json.dumps({'SCA_artifact_audit': 'passed', 'fit_count': len(records),
        'effective_test_scale_warnings': sum(r['effective_tests_exceeds_gene_count'] for r in records)}), flush=True)


if __name__ == '__main__':
    main()
