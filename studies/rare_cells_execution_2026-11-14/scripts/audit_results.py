"""Read-only numerical audit of completed core results using saved artifacts.

No fitting, selection or protocol changes. The audit output is a new artifact.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t
from sklearn.metrics import average_precision_score

from build_raw_cache import ROOT, save_json, sha256


def main():
    assert Path.cwd().resolve() == ROOT
    output = ROOT/'results/core_result_audit_v1.json'
    if output.exists():
        raise RuntimeError('Audit already exists; preserve it')
    main_path = ROOT/'results/main_fits_v1/SUMMARY.json'
    analysis_path = ROOT/'results/analysis_v1/RESULTS.json'
    summary_path = ROOT/'results/analysis_v1/SUMMARY.json'
    readout_path = ROOT/'results/readouts_v1/SUMMARY.json'
    main = json.loads(main_path.read_text())
    analysis = json.loads(analysis_path.read_text())
    summary = json.loads(summary_path.read_text())
    readout = json.loads(readout_path.read_text())
    assert main['status'] == analysis['status'] == readout['status'] == 'complete'
    assert summary['source_sha256'] == sha256(analysis_path)
    assert analysis['main_fits_sha256'] == readout['main_fits_sha256'] == sha256(main_path)
    assert analysis['readouts_sha256'] == sha256(readout_path)
    assert len(main['fits']) == len(analysis['records']) == 135
    assert len(readout['records']) == 150
    lookup = {r['run']: r for r in main['fits']}
    rlookup = {r['source_run']: r for r in readout['records'] if r['source_run'] != 'input'}
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    donor_ids = obs.donor_id.to_numpy()
    labels = obs.AuthorCellType.to_numpy()
    checked, max_mse_error, max_A_error, max_AP_error = 0, 0., 0., 0.
    for fold in range(3):
        data = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(data/'expression_log1p.npz')
        parts = np.load(data/'partitions.npz')
        meta = json.loads((data/'manifest.json').read_text())
        markers = np.asarray(meta['panel_local']['cDC2'])
        mean = np.load(data/'training_reference_mean.npy')
        for record in [r for r in analysis['records'] if r['fold'] == fold]:
            fit = lookup[record['run']]
            model_path = ROOT/record['run']/'selected.npz'
            assert sha256(model_path) == fit['selected_sha256']
            saved = np.load(model_path)
            W, b = saved['W'].astype(float), saved['b'].astype(float)
            gram = W[:, markers].T@W
            numerator = ((W[:, markers]**2).sum(0))**2
            denominator = (gram**2).sum(1)
            D = np.divide(numerator, denominator, out=np.zeros(len(markers)), where=denominator>0)
            error = abs(float(D.mean())-record['geometry']['A'])
            max_A_error = max(max_A_error, error)
            np.testing.assert_allclose(D, record['geometry']['marker_D'], rtol=1e-10, atol=1e-13)
            readout_record = rlookup[record['run']]
            score_path = ROOT/readout_record['readout_folder']/'scores.npz'
            assert sha256(score_path) == readout_record['scores_sha256']
            scores = np.load(score_path)
            for donor, measured in record['donors'].items():
                rows = parts['test'][donor_ids[parts['test']] == donor]
                x = matrix[rows].astype(float)
                prediction = np.asarray(x@gram.T)+b[markers]
                if record['model'] == 'relu':
                    prediction = np.maximum(prediction, 0)
                truth = x[:, markers].toarray()
                for name, mask in [('target', labels[rows] == 'cDC2'),
                                   ('reference', labels[rows] == 'Pre-cDC'),
                                   ('all', np.ones(len(rows), dtype=bool))]:
                    errors = ((prediction[mask]-truth[mask])**2).mean(0)
                    constant = ((mean[markers]-truth[mask])**2).mean(0)
                    declared = measured['errors'][name]
                    assert int(mask.sum()) == declared['n']
                    np.testing.assert_allclose(errors, declared['per_gene_mse'], rtol=1e-10, atol=1e-12)
                    np.testing.assert_allclose(constant, declared['per_gene_mean_predictor_mse'], rtol=1e-10, atol=1e-12)
                    max_mse_error = max(max_mse_error, abs(errors.mean()-declared['marker_mse']))
                related = rows[np.isin(labels[rows], ['cDC2', 'Pre-cDC'])]
                for family in ['linear', 'mlp']:
                    ap = float(average_precision_score(labels[related] == 'cDC2', scores[family][related]))
                    expected = measured['identification'][family]['AP']
                    max_AP_error = max(max_AP_error, abs(ap-expected))
                    np.testing.assert_allclose(ap, expected, atol=1e-13, rtol=0)
                checked += 1
    contrasts = {}
    for role in ['primary', 'sensitivity']:
        values = {'high': [], 'low': [], 'weighted': []}
        for condition in values:
            for seed in range(5):
                rows = [r for r in analysis['records'] if r['model'] == 'relu' and
                        (r['width_role'], r['condition'], r['seed']) == (role, condition, seed)]
                assert len(rows) == 3 and len({r['fold'] for r in rows}) == 3
                values[condition].append(np.mean([r['geometry']['A'] for r in rows]))
        for key, left, right in [('C_A', 'low', 'high'), ('C_w', 'weighted', 'low')]:
            paired = np.asarray(values[left])-values[right]
            average = float(paired.mean())
            half = float(t.ppf(.975, 4)*np.std(paired, ddof=1)/np.sqrt(5))
            expected = summary['hypotheses'][role][key]
            np.testing.assert_allclose([average, average-half, average+half],
                                       [expected['mean'], expected['low'], expected['high']], atol=1e-13)
            contrasts[f'{role}_{key}'] = paired.tolist()
    save_json(output, {'status': 'passed', 'donor_model_records_checked': checked,
        'max_marker_MSE_difference': float(max_mse_error), 'max_A_difference': float(max_A_error),
        'max_AP_difference': float(max_AP_error), 'paired_seed_contrasts': contrasts,
        'main_sha256': sha256(main_path), 'analysis_sha256': sha256(analysis_path),
        'summary_sha256': sha256(summary_path), 'script_sha256': sha256(Path(__file__)),
        'scope': 'independent saved-artifact arithmetic; no refitting or changed decisions'})
    print(json.dumps({'result_audit': 'passed', 'records_checked': checked}), flush=True)


if __name__ == '__main__':
    main()
