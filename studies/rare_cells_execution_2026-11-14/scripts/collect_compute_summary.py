"""Summarize recorded execution costs without refitting or reading outcomes.

Fit timers are wall durations inside individual calls. Summing parallel fit
timers does not give job elapsed time or measured CPU/GPU utilization.
"""
import json
import math
import os
import statistics
from datetime import datetime
from pathlib import Path

from build_raw_cache import ROOT, save_json, sha256


def duration_summary(seconds):
    values = [float(value) for value in seconds]
    if not values or not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError('Expected nonempty, finite, nonnegative durations')
    return {'count': len(values), 'sum_fit_wall_seconds': math.fsum(values),
            'median_fit_wall_seconds': statistics.median(values),
            'min_fit_wall_seconds': min(values), 'max_fit_wall_seconds': max(values)}


def elapsed_seconds(start, end):
    value = (datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds()
    if value < 0:
        raise ValueError('End precedes start')
    return value


def main():
    assert Path.cwd().resolve() == ROOT and ROOT.stat().st_uid == os.getuid()
    destination = ROOT/'results/compute_summary_v1.json'
    if destination.exists():
        raise RuntimeError('Compute summary already exists; preserve it')
    sources = {}

    def read(relative):
        path = ROOT/relative
        sources[str(relative)] = sha256(path)
        return json.loads(path.read_text())

    phase_counts = {'width_selection_v1': 45, 'main_fits_v1': 135,
                    'synthetic_reference_v1': 20}
    phases, individual = {}, []
    for phase, expected in phase_counts.items():
        paths = sorted((ROOT/'results'/phase).glob('*/result.json'))
        assert len(paths) == expected, (phase, len(paths), expected)
        records = []
        for path in paths:
            result = read(path.relative_to(ROOT))
            config_path = path.with_name('config.json')
            config = read(config_path.relative_to(ROOT))
            assert result['config_sha256'] == sources[str(config_path.relative_to(ROOT))]
            row = {'phase': phase, 'run': str(path.parent.relative_to(ROOT)),
                   'device': config['device'], 'width': config['width'],
                   'seconds': result['seconds'], 'steps': result['steps']}
            records.append(row)
        phases[phase] = {**duration_summary(r['seconds'] for r in records),
                         'devices': sorted({r['device'] for r in records})}
        individual.extend(records)
    assert phases['main_fits_v1']['devices'] == ['cpu']

    original = read('manifests/cpu_core_pipeline_state.json')
    assert original['status'] == 'requires_review' and original['current_stage'] == 'main_fits'
    assert original['error'].startswith('main_fits returned ')
    phases['main_fits_v1']['controller_elapsed_seconds'] = elapsed_seconds(
        original['stage_started_utc'], original['stopped_utc'])
    phases['main_fits_v1']['elapsed_scope'] = (
        'Four-worker main stage including PCA checks and its terminal metadata error; '
        'the metadata repair is recorded separately.')

    incremental = read('results/incremental_readouts_v1/SUMMARY.json')
    canonical = read('results/readouts_v1/SUMMARY.json')
    assert incremental['status'] == canonical['status'] == 'complete'
    assert len(incremental['records']) == len(canonical['records']) == 150
    actual = {r['readout_folder']: r for r in incremental['records']}
    assert len(actual) == 150
    for record in canonical['records']:
        original_record = actual[record['readout_folder']]
        for key in ['scores_sha256', 'selection_sha256']:
            assert record[key] == original_record[key]
    phases['readouts'] = {
        **duration_summary(r['seconds'] for r in actual.values()),
        'device': 'GPU 1 for MLP fits; CPU for logistic fits',
        'driver_elapsed_seconds': incremental['seconds'],
        'elapsed_includes_waits_for_CPU_models': True,
        'canonical_reuse_seconds_excluded': True}

    sca = read('results/sca_fits_v1/SUMMARY.json')
    validity = read('manifests/sca_numerical_status.json')
    assert sca['status'] == 'complete' and len(sca['records']) == 60
    phases['sca'] = {**duration_summary(r['wall_seconds'] for r in sca['records']),
                     'measured_process_cpu_seconds': sca['cpu_seconds'],
                     'numerical_status': validity['status'],
                     'timing_gate_fits_counted_once': True}

    secondary = read('results/secondary_selection_v1/SUMMARY.json')
    gate = read('results/secondary_selection_v1/timing_gate.json')
    assert secondary['status'] in {'complete', 'omitted_by_predeclared_resource_gate'}
    secondary_paths = sorted((ROOT/'results/secondary_selection_v1').glob('*/selection.json'))
    secondary_records = [read(path.relative_to(ROOT)) for path in secondary_paths]
    assert len(secondary_records) == (60 if secondary['status'] == 'complete' else 2)
    phases['secondary'] = {**duration_summary(r['seconds'] for r in secondary_records),
                           'status': secondary['status'], 'gate': gate,
                           'driver_elapsed_seconds': secondary.get('wall_seconds')}
    repair = read('results/cpu_metadata_repair_v1.json')
    save_json(destination, {
        'status': 'complete', 'phases': phases, 'representation_records': individual,
        'source_hashes': sources, 'script_sha256': sha256(Path(__file__)),
        'PCA_original_fit_seconds': None,
        'PCA_timing_note': 'Original PCA timers were not saved after the serialization error.',
        'metadata_repair_status': repair['status'],
        'scope': 'Recorded main-study fit durations, not total project labor or GPU utilization.',
        'excluded': ['Environment setup', 'Data download and preprocessing',
                     'Numerical development and smoke tests', 'Audits and plotting',
                     'Observation and GPU-slot waits outside each recorded timer']})
    print(json.dumps({'compute_summary': 'complete', 'representation_fits': len(individual)}))


if __name__ == '__main__':
    main()
