"""Complete metadata after the specific PCA JSON-bool failure; no model refit."""
import json
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from build_raw_cache import ROOT, save_json, sha256
from audit_training_records import validate_history
from run_main_fits_cpu import descriptors


def pca_record(x, weights, reference, result):
    start = time.monotonic()
    x = np.asarray(x)
    weights = np.ones(len(x)) if weights is None else np.asarray(weights)
    W, b, eigenvalues = (np.asarray(reference[key], dtype=float)
                          for key in ['W', 'b', 'eigenvalues'])
    width, genes = W.shape
    assert x.shape[1] == genes and len(eigenvalues) == width+1
    assert np.isfinite(W).all() and np.isfinite(b).all()
    assert np.isfinite(eigenvalues).all() and np.all(np.diff(eigenvalues) <= 1e-12)
    np.testing.assert_allclose(W@W.T, np.eye(width), atol=1e-10, rtol=0)
    mean = np.average(x.astype(float), axis=0, weights=weights)
    np.testing.assert_allclose(b, mean-(mean@W.T)@W, atol=1e-10, rtol=0)
    mean_error = float(np.average(((x-mean)**2).mean(1), weights=weights))
    optimum = float(mean_error-eigenvalues[:width].sum()/genes)
    direct_sum = 0.
    for first in range(0,len(x),2048):
        block = x[first:first+2048].astype(float)
        residual = block-((block@W.T)@W+b)
        direct_sum += float(np.dot((residual**2).mean(1), weights[first:first+2048]))
    direct = direct_sum/weights.sum()
    np.testing.assert_allclose(direct, optimum, atol=1e-11, rtol=1e-10)
    assert mean_error > optimum >= 0
    final_excess = float((result['final_train_mse']-optimum)/(mean_error-optimum))
    selected_excess = float((result['selected_train_mse']-optimum)/(mean_error-optimum))
    return {'train_mse': optimum, 'mean_train_mse': mean_error,
        'eigenvalues_including_next': eigenvalues.tolist(),
        'cutoff_eigengap': float(eigenvalues[-2]-eigenvalues[-1]),
        'final_relative_excess': final_excess, 'selected_relative_excess': selected_excess,
        'optimization_warning': bool(final_excess > .05), 'seconds': None,
        'timing_note': 'original PCA runtime was lost at JSON serialization; not reconstructed',
        'metadata_completion_seconds': time.monotonic()-start,
        'direct_saved_PCA_mse': float(direct),
        'completion': 'saved arrays retained; checked weighted-variance identity; Python-native JSON scalars'}


def main():
    assert Path.cwd().resolve() == ROOT
    base = ROOT/'results/main_fits_v1'
    assert not (base/'SUMMARY.json').exists()
    state = json.loads((ROOT/'manifests/cpu_core_pipeline_state.json').read_text())
    assert state['status'] == 'requires_review' and state['current_stage'] == 'main_fits'
    log_path = ROOT/'logs/main_fits_pipeline.log'
    log = log_path.read_text()
    assert 'TypeError: Object of type bool_ is not JSON serializable' in log
    assert 'pca_path' in log and 'save_json' in log
    lock = json.loads((base/'lock.json').read_text())
    assert lock['device'] == 'cpu'
    assert lock['driver_sha256'] == sha256(ROOT/'scripts/run_main_fits_cpu.py')
    assert lock['fitter_sha256'] == sha256(ROOT/'scripts/train_ae.py')
    assert lock['core_sha256'] == sha256(ROOT/'scripts/study_core.py')
    config = json.loads((ROOT/'configs/TRAINING_LOCK.json').read_text())
    selections = json.loads((ROOT/'results/width_selection_v1/SUMMARY.json').read_text())
    tasks = descriptors(selections, config['main_seeds'])
    assert len(tasks) == 135 and len(list(base.glob('*/result.json'))) == 135
    records, repairs, cache = [], [], {}
    for fold, seed, condition, wi, width, relu in tasks:
        kind = 'relu' if relu else 'linear'
        run = base/f'f{fold}_s{seed}_d{width}_{condition}_{kind}'
        fitted = json.loads((run/'config.json').read_text())
        result = json.loads((run/'result.json').read_text())
        assert fitted['metadata']['main_lock'] == lock
        assert fitted['device'] == 'cpu' and fitted['train_shape'] == [20000,2000]
        assert fitted['epochs'] == config['epochs']
        assert fitted['lr'] == config['learning_rate'] and fitted['batch'] == config['batch_size']
        assert fitted['width'] == width and fitted['seed'] == seed and fitted['relu'] == relu
        assert result['config_sha256'] == sha256(run/'config.json')
        assert result['selected_sha256'] == sha256(run/'selected.npz')
        history = [json.loads(line) for line in (run/'history.jsonl').read_text().splitlines()]
        validate_history(fitted, result, history)
        sample_path = ROOT/f'data/processed/fold_{fold}/samples_seed_{seed}.npz'
        assert fitted['metadata']['sample_sha256'] == sha256(sample_path)
        record = {'fold': fold, 'seed': seed, 'width': width,
            'width_role': 'primary' if wi == 0 else 'sensitivity',
            'condition': condition, 'model': kind, 'run': str(run.relative_to(ROOT)), **result}
        if not relu:
            if cache.get('fold') != fold:
                cache = {'fold': fold, 'matrix': sparse.load_npz(
                    ROOT/f'data/processed/fold_{fold}/expression_log1p.npz')}
            samples = np.load(sample_path)
            train = cache['matrix'][samples[condition]].toarray()
            weights = samples['weights'] if condition == 'weighted' else None
            reference_path = run/'pca_reference.npz'
            reference_digest = sha256(reference_path)
            reference = np.load(reference_path)
            measured = pca_record(train, weights, reference, result)
            pca_path = run/'pca_check.json'
            if pca_path.exists():
                previous = json.loads(pca_path.read_text())
                for key in ['train_mse','mean_train_mse','final_relative_excess','selected_relative_excess']:
                    np.testing.assert_allclose(previous[key], measured[key], rtol=1e-10, atol=1e-11)
            else:
                save_json(pca_path, measured)
            assert sha256(reference_path) == reference_digest
            record['pca_check'] = json.loads(pca_path.read_text())
            repairs.append({'run': record['run'], 'pca_reference_sha256': reference_digest,
                            'pca_json_sha256': sha256(pca_path)})
        records.append(record)
    assert len(records) == 135 and len(repairs) == 45
    report_path = ROOT/'results/cpu_metadata_repair_v1.json'
    assert not report_path.exists()
    save_json(report_path, {'status': 'passed', 'models_unchanged': 135,
        'PCA_records_completed_and_checked': repairs, 'original_failure_log_sha256': sha256(log_path),
        'script_sha256': sha256(Path(__file__)),
        'amendment_sha256': sha256(ROOT/'docs/CPU_METADATA_REPAIR.md'),
        'scope': 'metadata completion only; no fitting, selection, geometry or held-out outcomes'})
    save_json(base/'SUMMARY.json', {'status': 'complete', 'fits': records, 'lock': lock,
        'completion_script_sha256': sha256(Path(__file__)),
        'metadata_repair_sha256': sha256(report_path),
        'scope': 'original CPU fits; metadata repaired from saved artifacts before held-out evaluation'})
    print(json.dumps({'main_fit_manifest': 'complete', 'fits': len(records),
                      'repaired_PCA_records': len(repairs)}), flush=True)


if __name__ == '__main__':
    main()
