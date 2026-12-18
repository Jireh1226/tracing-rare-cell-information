"""Complete planned input references and checkpoint tracing, without refitting.

This is additive to the source-locked main pipeline. It cannot select models,
change hypotheses, or overwrite its own completed output.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_raw_cache import ROOT, save_json, sha256
from readouts import ap_with_null
from study_core import dimensionality


def direct_marker_dimensionality(W, markers):
    """Independent Gram-row calculation to audit the efficient implementation."""
    W = np.asarray(W, dtype=np.float64)
    gram = W[:, markers].T @ W
    norm2 = (W[:, markers] ** 2).sum(0)
    denominator = (gram ** 2).sum(1)
    return np.divide(norm2 ** 2, denominator, out=np.zeros(len(markers)),
                     where=denominator > 0)


def checkpoint_record(saved, markers):
    W = saved['W'].astype(np.float64)
    D, norms = dimensionality(W)
    direct = direct_marker_dimensionality(W, markers)
    np.testing.assert_allclose(D[markers], direct, rtol=1e-10, atol=1e-13)
    if not np.isfinite(D).all() or np.any(D < -1e-12) or np.any(D > 1 + 1e-10):
        raise AssertionError('Invalid feature-dimensionality range')
    median = float(np.median(norms[norms > 0])) if np.any(norms > 0) else 0.
    return {'A': float(D[markers].mean()), 'marker_D': D[markers].tolist(),
            'marker_norm': norms[markers].tolist(), 'gene_norm_median': median,
            'direct_formula_max_error': float(np.max(np.abs(D[markers]-direct)))}


def main():
    assert Path.cwd().resolve() == ROOT
    main_path = ROOT / 'results/main_fits_v1/SUMMARY.json'
    readout_path = ROOT / 'results/readouts_v1/SUMMARY.json'
    result_path = ROOT / 'results/analysis_v1/RESULTS.json'
    fitted = json.loads(main_path.read_text())
    readouts = json.loads(readout_path.read_text())
    results = json.loads(result_path.read_text())
    assert fitted['status'] == readouts['status'] == results['status'] == 'complete'
    assert readouts['main_fits_sha256'] == sha256(main_path)
    assert results['main_fits_sha256'] == sha256(main_path)
    assert results['readouts_sha256'] == sha256(readout_path)
    out = ROOT / 'results/diagnostics_v1'
    out.mkdir(exist_ok=False)
    obs = pd.read_csv(ROOT / 'data/raw/hca_observations.csv.gz', index_col=0,
                      low_memory=False)
    target = (obs.AuthorCellType == 'cDC2').to_numpy()
    related = obs.AuthorCellType.isin(['cDC2', 'Pre-cDC']).to_numpy()
    donors = obs.donor_id.to_numpy()
    input_rows, trajectories, warnings, selection_rows = [], [], [], []
    lookup = {r['run']: r for r in results['records']}
    assert len(lookup) == len(fitted['fits']) == 135
    for fold in range(3):
        folder = ROOT / f'data/processed/fold_{fold}'
        meta = json.loads((folder / 'manifest.json').read_text())
        parts = np.load(folder / 'partitions.npz')
        markers = np.asarray(meta['panel_local']['cDC2'])
        inputs = [r for r in readouts['records']
                  if r['source_run'] == 'input' and r['fold'] == fold]
        assert len(inputs) == 5
        for r in inputs:
            scores_path = ROOT / r['readout_folder'] / 'scores.npz'
            assert sha256(scores_path) == r['scores_sha256']
            scores = np.load(scores_path)
            for donor in meta['test_donors']:
                rr = parts['test'][(donors[parts['test']] == donor) & related[parts['test']]]
                permutation_seed = 100000 + int(donor.split('BM')[-1])
                for family in ['linear', 'mlp']:
                    measured = ap_with_null(target[rr], scores[family][rr], permutation_seed)
                    input_rows.append({'fold': fold, 'seed': r['seed'], 'donor': donor,
                                       'family': family, **measured})
        for fit in [r for r in fitted['fits'] if r['fold'] == fold]:
            path = ROOT / fit['run']
            selected = path / 'selected.npz'
            assert sha256(selected) == fit['selected_sha256']
            selected_geometry = checkpoint_record(np.load(selected), markers)
            np.testing.assert_allclose(selected_geometry['A'], lookup[fit['run']]['geometry']['A'],
                                       rtol=1e-12, atol=1e-14)
            for checkpoint in sorted(path.glob('checkpoint_*.npz')):
                epoch = int(checkpoint.stem.split('_')[-1])
                geometry = checkpoint_record(np.load(checkpoint), markers)
                trajectories.append({k: fit[k] for k in
                    ['fold', 'seed', 'width', 'width_role', 'condition', 'model', 'run']} |
                    {'epoch': epoch, 'checkpoint_sha256': sha256(checkpoint), **geometry})
            if fit.get('pca_check', {}).get('optimization_warning'):
                warnings.append({'kind': 'linear_final_training_gap', 'run': fit['run'],
                                 'details': fit['pca_check']})
    for r in readouts['records']:
        path = ROOT / r['readout_folder'] / 'selection.json'
        assert sha256(path) == r['selection_sha256']
        selection = json.loads(path.read_text())
        for config in selection['configurations']:
            if config['family'] == 'linear' and config['warnings']:
                warnings.append({'kind': 'logistic_convergence', 'readout': r['readout_folder'],
                                 'details': config})
        selection_rows.append({'readout': r['readout_folder'], 'linear_C': selection['linear']['C'],
                               'mlp_lr': selection['MLP']['learning_rate'],
                               'mlp_decay': selection['MLP']['weight_decay'],
                               'mlp_epoch': selection['MLP']['selected_epoch']})
    pd.DataFrame(input_rows).to_csv(out / 'input_reference_donor_scores.csv', index=False)
    pd.DataFrame(selection_rows).to_csv(out / 'readout_selections.csv', index=False)
    save_json(out / 'checkpoint_trajectories.json', trajectories)
    save_json(out / 'warnings.json', warnings)
    save_json(out / 'SUMMARY.json', {'status': 'complete', 'n_input_donor_scores': len(input_rows),
        'n_checkpoint_records': len(trajectories), 'n_warnings': len(warnings),
        'main_fits_sha256': sha256(main_path), 'readouts_sha256': sha256(readout_path),
        'analysis_sha256': sha256(result_path), 'script_sha256': sha256(Path(__file__)),
        'scope': 'planned diagnostics; no model selection or refitting from held-out outcomes'})
    print(json.dumps({'diagnostics_complete': True, 'warnings': len(warnings)}), flush=True)


if __name__ == '__main__':
    main()
