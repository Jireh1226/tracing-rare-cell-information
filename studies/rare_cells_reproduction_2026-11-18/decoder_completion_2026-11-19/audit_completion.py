"""Independent prediction/selection replay and summary. No fitting."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '4'
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
ROOT = Path('/work/rare-cell-study')
REVIEW = ROOT / 'claude_review_20261118/out'


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def score(y, pred, donors, mask):
    means, biases, residuals, cors = [], [], [], []
    for d in np.unique(donors[mask]):
        k = (donors == d) & mask
        a, b = y[k], pred[k]
        error = a - b
        mse = np.mean(error ** 2, axis=0)
        bias = np.mean(error, axis=0) ** 2
        centered = np.var(error, axis=0)
        assert np.allclose(mse, bias + centered, atol=1e-8)
        means.append(mse)
        biases.append(bias)
        residuals.append(centered)
        cors.append([float(np.corrcoef(a[:, j], b[:, j])[0, 1])
                     if min(a[:, j].std(), b[:, j].std()) > 1e-10 else 0. for j in range(3)])
    return {'mse': float(np.mean(means)), 'per_marker_mse': np.mean(means, axis=0).tolist(),
            'bias2': float(np.mean(biases)), 'centered_error': float(np.mean(residuals)),
            'correlations': np.mean(cors, axis=0).tolist()}


def main():
    torch.set_num_threads(4)
    rows, maxerr, assertions = [], 0., 0
    for f in range(4):
        directory = OUT / f'fold{f}'
        data = np.load(directory / 'targets.npz')
        records = json.loads((directory / 'RESULTS.json').read_text())
        provenance = json.loads((directory / 'AUDIT.json').read_text())
        assert all(sha(p) == h for p, h in provenance['unchanged_inputs'].items())
        assert len(records) == 4
        ys, ds, ts = [data[k] for k in ('test', 'test_donors', 'test_target')]
        yv, dv, tv = [data[k] for k in ('validation', 'validation_donors', 'validation_target')]
        for rec in records:
            name = rec['model'] + '_' + rec['condition']
            p = np.load(directory / (name + '_predictions.npz'))
            code = np.load(directory / (name + '_codes.npz'))
            baseline = json.loads((REVIEW / f'F_weighted_large_{rec["model"]}_fold{f}.json').read_text())
            old = next(r for r in baseline if r['condition'] == rec['condition'])
            old_mse = (old['errors_linear'] if rec['model'] == 'pca' else old['curve'][-1]['errors'])['test_target']['marker_mse']
            assert abs(rec['original']['target_mse'] - old_mse) < 1e-4
            summary = {'fold': f, 'model': rec['model'], 'condition': rec['condition'], 'readouts': {}}
            for key in ['original', 'ridge', 'mlp0', 'mlp1', 'mlp2']:
                actual = score(ys, p[key], ds, ts)
                expected = rec[key] if key in ['original', 'ridge'] else rec['mlp'][int(key[-1])]
                assert np.isclose(actual['mse'], expected['target_mse'], atol=1e-9)
                summary['readouts'][key] = actual
                assertions += 1
                if key == 'original':
                    continue
                selection = expected['selection']
                val = score(yv, p[key + '_validation'], dv, tv)['mse']
                assert np.isclose(val, selection['validation_mse'], atol=1e-7)
                assert np.isclose(min(t['validation_mse'] for t in selection['trace']), val, atol=1e-7)
                if key == 'ridge':
                    coeff = np.load(directory / (name + '_ridge.npy'))
                    pred = ((code['test'] - code['zm']) / code['zs']) @ coeff * code['ys'] + code['ym']
                else:
                    net = torch.nn.Sequential(torch.nn.Linear(50, 128), torch.nn.ReLU(),
                          torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 3))
                    net.load_state_dict(torch.load(directory / (name + '_' + key + '.pt'), weights_only=True, map_location='cpu'))
                    net.eval()
                    with torch.no_grad():
                        pred = net(torch.tensor((code['test'] - code['zm']) / code['zs'], dtype=torch.float32)).numpy().astype(float) * code['ys'] + code['ym']
                err = float(np.max(np.abs(pred - p[key])))
                maxerr = max(maxerr, err)
                assert err < 1e-4, (name, key, err)
                assertions += 3
            summary['ridge_alpha'] = rec['ridge']['selection']['alpha']
            summary['mlp_epochs'] = [r['selection']['best_epoch'] for r in rec['mlp']]
            summary['mlp_caps'] = [r['selection']['epoch_limit'] for r in rec['mlp']]
            # Mean score over seeds, not an ensemble of their predictions.
            summary['readouts']['mlp_mean'] = {key: np.mean([summary['readouts'][f'mlp{s}'][key] for s in range(3)], axis=0).tolist()
                                                for key in summary['readouts']['mlp0']}
            rows.append(summary)
    groups = []
    for model in ['pca', 'relu']:
        for cond in ['low', 'weighted']:
            these = [r for r in rows if r['model'] == model and r['condition'] == cond]
            groups.append({'model': model, 'condition': cond,
                'means': {k: {v: np.mean([r['readouts'][k][v] for r in these], axis=0).tolist()
                             for v in these[0]['readouts'][k]} for k in ['original', 'ridge', 'mlp_mean']}})
    result = {'status': 'passed', 'representations': 16, 'ridge_fits_selected': 16, 'mlp_fits': 48,
              'metric_and_replay_assertions': assertions, 'max_prediction_replay_error': maxerr,
              'groups': groups, 'folds': rows, 'audit_script_sha256': sha(Path(__file__))}
    (HERE / 'SUMMARY.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'folds'}, indent=2))


if __name__ == '__main__':
    main()
