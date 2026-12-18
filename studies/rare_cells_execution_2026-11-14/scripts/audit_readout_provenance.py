"""Audit saved readouts without refitting or evaluating test-label outcomes.

Checks selection records, training-only scaling, and saved-weight predictions.
The observation table is parsed, but labels are used only on validation rows.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score

from build_raw_cache import ROOT, save_json, sha256


def validate_selection(selection, seed):
    assert selection['seed'] == seed
    assert selection['selection_scope'] == 'training/validation only'
    assert selection['tuning_budget_per_family'] == 9
    records = selection['configurations']
    linear = [r for r in records if r['family'] == 'linear']
    neural = [r for r in records if r['family'] == 'MLP']
    assert len(records) == 18 and len(linear) == len(neural) == 9
    np.testing.assert_array_equal([r['C'] for r in linear], np.logspace(-4, 4, 9))
    assert [(r['learning_rate'], r['weight_decay']) for r in neural] == [
        (lr, decay) for lr in [1e-4, 1e-3, 1e-2] for decay in [0., 1e-4, 1e-2]]
    for record in records:
        assert np.isfinite(record['validation_related_ap'])
        assert 0 <= record['validation_related_ap'] <= 1
    for record in neural:
        curve = np.asarray(record['validation_bce_curve'])
        assert curve.shape == (101,) and np.isfinite(curve).all()
        selected = int(np.argmin(curve))
        assert record['selected_epoch'] == selected
        assert record['validation_bce'] == curve[selected]
    # max preserves the first configuration in a validation-AP tie.
    winner_linear = max(linear, key=lambda r: r['validation_related_ap'])
    winner_neural = max(neural, key=lambda r: r['validation_related_ap'])
    assert selection['linear'] == winner_linear
    assert selection['MLP'] == {k: v for k, v in winner_neural.items()
                                if k != 'validation_bce_curve'}
    return sum(bool(r['warnings']) for r in linear)


def predict_saved_mlp(x, saved):
    # float64 arithmetic is an independent check of the saved float32 network.
    hidden = np.maximum(x.astype(np.float64) @ saved['0.weight'].T + saved['0.bias'], 0)
    return (hidden @ saved['2.weight'].T + saved['2.bias']).ravel()


def audit_record(record, matrix, parts, labels, related):
    folder = ROOT/record['readout_folder']
    assert sha256(folder/'selection.json') == record['selection_sha256']
    assert sha256(folder/'scores.npz') == record['scores_sha256']
    selection = json.loads((folder/'selection.json').read_text())
    convergence_warnings = validate_selection(selection, record['seed'])
    probe, validation, test = (parts[key] for key in ['probe', 'validation', 'test'])
    assert len(probe) == len(np.unique(probe)) == 500
    assert not np.intersect1d(probe, validation).size
    assert not np.intersect1d(probe, test).size
    assert not np.intersect1d(validation, test).size
    checked_rows = np.concatenate([probe[:64], validation[:64]])
    if record['source_run'] == 'input':
        probe_features = matrix[probe].toarray()
        checked_features = matrix[checked_rows].toarray()
    else:
        model_path = ROOT/record['source_run']/'selected.npz'
        assert sha256(model_path) == record['selected_representation_sha256']
        W = np.load(model_path)['W']
        probe_features = np.asarray(matrix[probe] @ W.T, dtype=np.float32)
        checked_features = np.asarray(matrix[checked_rows] @ W.T, dtype=np.float32)
    mean = probe_features.mean(0, dtype=np.float64)
    std = probe_features.std(0, dtype=np.float64)
    std[std < 1e-6] = 1
    scaler = np.load(folder/'scaler.npz')
    np.testing.assert_allclose(scaler['mean'], mean, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(scaler['std'], std, atol=1e-12, rtol=1e-12)
    x = ((checked_features-mean)/std).astype(np.float32)
    scores = np.load(folder/'scores.npz')
    assert set(scores.files) == {'linear', 'mlp'}
    for key in scores.files:
        assert scores[key].shape == (matrix.shape[0],) and np.isfinite(scores[key]).all()
    linear = np.load(folder/'linear.npz')
    reconstructed_linear = (x @ linear['coefficient'].T + linear['intercept']).ravel()
    reconstructed_mlp = predict_saved_mlp(x, np.load(folder/'mlp.npz'))
    errors = {}
    for family, reconstructed in [('linear', reconstructed_linear), ('mlp', reconstructed_mlp)]:
        # Float64 CPU recomputation versus saved float32 GPU output.
        np.testing.assert_allclose(reconstructed, scores[family][checked_rows], atol=3e-5, rtol=3e-5)
        errors[family] = float(np.max(np.abs(reconstructed-scores[family][checked_rows])))
    rows = validation[related[validation]]
    ap_differences = {}
    for family, key in [('linear', 'linear'), ('mlp', 'MLP')]:
        actual = average_precision_score(labels[rows], scores[family][rows])
        ap_differences[family] = float(actual-selection[key]['validation_related_ap'])
    # Small ranking changes can follow the saved float32 cast or batching.
    # Preserve them instead of silently replacing the original selection.
    flags = [family for family, delta in ap_differences.items() if abs(delta) > 1e-5]
    return {'name': record['name'], 'checked_prediction_rows': len(checked_rows),
        'max_logit_reconstruction_error': errors, 'validation_AP_rounding_difference': ap_differences,
        'validation_AP_discrepancy_flags': flags, 'linear_warning_configurations': convergence_warnings,
        'scaler_sha256': sha256(folder/'scaler.npz'),
        'linear_weights_sha256': sha256(folder/'linear.npz'),
        'mlp_weights_sha256': sha256(folder/'mlp.npz')}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-all', action='store_true')
    parser.add_argument('--output-name', required=True)
    args = parser.parse_args()
    assert Path.cwd().resolve() == ROOT
    assert Path(args.output_name).name == args.output_name and args.output_name.endswith('.json')
    destination = ROOT/'results'/args.output_name
    assert not destination.exists()
    ledger = ROOT/'results/incremental_readouts_v1'
    path = ledger/('SUMMARY.json' if args.require_all else 'progress.json')
    raw_snapshot = path.read_bytes()
    snapshot = json.loads(raw_snapshot)
    records = snapshot['records']
    assert records and len({r['name'] for r in records}) == len(records)
    if args.require_all:
        assert snapshot['status'] == 'complete' and len(records) == 150
        canonical_path = ROOT/'results/readouts_v1/SUMMARY.json'
        canonical = json.loads(canonical_path.read_text())
        assert canonical['status'] == 'complete' and len(canonical['records']) == 150
        lookup = {r['readout_folder']: r for r in canonical['records']}
        for record in records:
            for key in ['source_run', 'scores_sha256', 'selection_sha256']:
                assert record[key] == lookup[record['readout_folder']][key]
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    labels = (obs.AuthorCellType == 'cDC2').to_numpy()
    related = obs.AuthorCellType.isin(['cDC2', 'Pre-cDC']).to_numpy()
    audited = []
    for fold in range(3):
        selected = [r for r in records if r['fold'] == fold]
        if not selected:
            continue
        folder = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(folder/'expression_log1p.npz')
        parts = np.load(folder/'partitions.npz')
        for record in selected:
            audited.append(audit_record(record, matrix, parts, labels, related))
    import hashlib
    flags = [r['name'] for r in audited if r['validation_AP_discrepancy_flags']]
    save_json(destination, {'status': 'passed_with_flags' if flags else 'passed',
        'scope': 'Readout provenance and numerical checks, with no test-label evaluation or refitting.',
        'complete_grid_required': args.require_all, 'readouts_checked': len(audited),
        'ledger_snapshot_sha256': hashlib.sha256(raw_snapshot).hexdigest(),
        'script_sha256': sha256(Path(__file__)), 'flagged_readouts': flags, 'records': audited})
    print(json.dumps({'audit': 'readout_provenance', 'checked': len(audited), 'flagged': len(flags)}))


if __name__ == '__main__':
    main()
