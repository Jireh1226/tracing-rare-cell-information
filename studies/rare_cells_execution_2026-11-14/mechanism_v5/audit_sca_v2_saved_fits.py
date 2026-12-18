"""Read-only verification of completed SCA representation artifacts; writes receipt only."""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def main(root):
    assert root.resolve() == Path('/work/rare-cell-study')
    start_time, start_cpu = time.monotonic(), time.process_time()
    here = root/'mechanism_v5'
    folder = here/'sca_v2_fits'
    summary = read(folder/'SUMMARY.json')
    gate = read(here/'sca_v2_audit/SUMMARY.json')
    timing = read(folder/'TIMING_GATE.json')
    initial = read(folder/'START.json')
    old = read(root/'results/sca_fits_v1/SUMMARY.json')
    widths = read(root/'results/width_selection_v1/SUMMARY.json')['folds']
    assert summary['status'] == 'complete' and gate['status'] == 'passed' and timing['passed']
    assert summary['classification_outcomes_observed'] is False
    assert timing['classification_outcomes_observed'] is False
    assert summary['input_hashes'] == initial['input_hashes']
    expected_hashes = dict(gate['input_hashes'])
    for name, value in summary['input_hashes'].items():
        assert name not in expected_hashes or expected_hashes[name] == value
        expected_hashes[name] = value
    for name, value in expected_hashes.items():
        assert sha(root/name) == value, name
    records = summary['records']
    keys = lambda r: (r['fold'], r['seed'], r['condition'], r['role'])
    expected = {(f, s, c, role) for f in range(3) for s in range(5)
                for c in ('low', 'high') for role in ('primary', 'sensitivity')}
    assert len(records) == 60 and {keys(r) for r in records} == expected
    assert len(timing['records']) == 2
    assert {keys(r) for r in timing['records']} == {(0, 0, 'low', role) for role in ('primary', 'sensitivity')}
    by_key = {keys(r): r for r in records}
    assert all(by_key[keys(r)] == r for r in timing['records'])
    gate_lookup = {(r['fold'], r['seed'], r['condition']): r for r in gate['records']}
    output = []
    loading_hashes = {}
    maximum_orthogonality_error = 0.0
    for record in records:
        f, seed, condition, role = keys(record)
        expected_width = widths[f]['selected_widths'][('primary', 'sensitivity').index(role)]
        assert record['width'] == expected_width
        sample_path = root/f'data/processed/fold_{f}/samples_seed_{seed}.npz'
        assert sha(sample_path) == record['sample_sha256']
        assert record['sample_sha256'] == gate['input_hashes'][str(sample_path.relative_to(root))]
        with np.load(sample_path, allow_pickle=False) as samples:
            assert samples[condition].shape == (20000,)
            assert np.unique(samples[condition]).size == 20000
        gate_record = gate_lookup[(f, seed, condition)]
        assert record['exponent'] == gate_record['exponent']
        assert record['audit_arrays_sha256'] == gate_record['arrays_sha256']
        gate_arrays = here/f'sca_v2_audit/f{f}_s{seed}_{condition}.npz'
        assert sha(gate_arrays) == record['audit_arrays_sha256']
        path = root/record['loadings_path']
        assert path.parent == folder/f'f{f}_s{seed}_{condition}_{role}'
        assert sha(path) == record['loadings_sha256']
        assert read(path.parent/'RESULT.json') == record
        with np.load(path, allow_pickle=False) as stored:
            assert stored.files == ['loadings']
            loading = stored['loadings']
        assert loading.shape == (2000, expected_width) and np.isfinite(loading).all()
        orthogonality_error = float(np.max(np.abs(loading.T@loading - np.eye(expected_width))))
        assert orthogonality_error <= 1e-8
        maximum_orthogonality_error = max(maximum_orthogonality_error, orthogonality_error)
        assert record['iterations'] == 3 and record['neighbors_excluding_self'] == 5
        assert len(record['history']) == 3
        history_ratios = []
        for iteration, history in enumerate(record['history'], 1):
            assert history['iteration'] == iteration
            values = np.asarray(history['eigenvalues'])
            variance = np.asarray(history['embedding_variance'])
            assert values.shape == variance.shape == (expected_width,)
            assert np.isfinite(values).all() and np.isfinite(variance).all()
            assert np.all(np.diff(values) <= 0)
            threshold = max(float(values[0]), np.finfo(float).tiny)*20000*np.finfo(float).eps
            assert values.min() > threshold and variance.min() > 1e-12
            pos, neg = history['positive_score_fraction'], history['negative_score_fraction']
            assert 0 <= pos <= 1 and 0 <= neg <= 1 and pos+neg <= 1+1e-12
            history_ratios.append(float(values.min()/threshold))
        assert record['cpu_seconds'] > 0 and record['wall_seconds'] > 0
        loading_hashes[str(path.relative_to(root))] = sha(path)
        output.append(dict(fold=f, seed=seed, condition=condition, role=role, width=expected_width,
                           orthogonality_max_error=orthogonality_error,
                           minimum_recorded_eigenvalue_margin=min(history_ratios),
                           loading_sha256=sha(path)))
    prior = float(old['cpu_seconds']) + 600 + float(gate['cpu_seconds'])
    assert abs(prior - initial['prior_cpu_charge']) < 1e-9
    timing_cpu = float(timing['timing_cpu_seconds'])
    timing_fit_cpu = sum(r['cpu_seconds'] for r in timing['records'])
    total_fit_cpu = sum(r['cpu_seconds'] for r in records)
    assert timing_cpu >= timing_fit_cpu
    grid_cpu = float(summary['cpu_charge']) - prior - timing_cpu
    grid_fit_cpu = total_fit_cpu - timing_fit_cpu
    assert grid_cpu >= grid_fit_cpu
    expected_projection = prior + 1.5*60*max(timing_cpu/2, max(r['cpu_seconds'] for r in timing['records']))
    assert abs(timing['estimated_cpu_charge']-expected_projection) < 1e-9
    assert timing['cap'] == 14400 and expected_projection <= 14400
    assert summary['cpu_charge'] <= 14400
    for name, value in expected_hashes.items():
        assert sha(root/name) == value, name
    for name, value in loading_hashes.items():
        assert sha(root/name) == value, name
    receipt = dict(
        status='passed', utc=datetime.now(timezone.utc).isoformat(), representations_checked=60,
        source_inputs_checked=len(expected_hashes), gate_assignment_hashes_checked=30,
        exact_coverage=True, all_sample_and_loading_hashes_match=True,
        maximum_orthogonality_error=maximum_orthogonality_error,
        cpu_accounting=dict(prior_v1_cpu=old['cpu_seconds'], old_diagnostic_allowance=600,
                            gate_cpu=gate['cpu_seconds'], prior_charge=prior,
                            timing_stage_cpu=timing_cpu, inferred_grid_stage_cpu=grid_cpu,
                            all_fit_call_cpu=total_fit_cpu,
                            non_fit_stage_overhead=timing_cpu+grid_cpu-total_fit_cpu,
                            timing_projected_total=expected_projection,
                            completed_total=summary['cpu_charge'], cap=14400),
        scope='Read-only source/data hashes and saved representation arrays/metadata; no classifier files accessed and no fitting performed.',
        limitations='Orthonormality is independently computed from loading arrays. Eigenvalue and training-embedding-variance thresholds are checked against recorded iteration metadata, not recomputed from biological expression. Stage CPU accounting consistency is verified from recorded clocks, not independently measured retrospectively.',
        audit_cpu_seconds=time.process_time()-start_cpu, audit_wall_seconds=time.monotonic()-start_time,
        evidence_hashes={str(p.relative_to(root)): sha(p) for p in
                         (folder/'SUMMARY.json', folder/'START.json', folder/'TIMING_GATE.json',
                          here/'sca_v2_audit/SUMMARY.json', Path(__file__))},
        records=output)
    destination = here/'SCA_V2_REPRESENTATION_AUDIT.json'
    assert not destination.exists(), 'Preserve completed audit'
    destination.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({k: receipt[k] for k in ('status', 'representations_checked',
                                             'maximum_orthogonality_error', 'cpu_accounting', 'audit_cpu_seconds')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.root)
