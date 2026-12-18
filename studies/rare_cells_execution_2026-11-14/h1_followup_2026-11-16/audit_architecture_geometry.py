"""Read-only matched-PCA and spectral audit of existing architecture controls.

All original five seeds, three folds, high/low conditions, and selected/final
checkpoints enter. This is exploratory accounting, not a new H1 test or model
selection. No fitting, test-expression scoring, or new preprocessing occurs.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.stats import t
from threadpoolctl import threadpool_limits

ROOT = Path('/work/rare-cell-study')
OUT = ROOT / 'h1_followup_2026-11-16'
sys.path.insert(0, str(ROOT / 'mechanism_v5'))
from readout_geometry import factorize, split_change


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def ci(values):
    a = np.asarray(values, float)
    assert a.shape == (5,) and np.isfinite(a).all()
    half = t.ppf(.975, 4) * a.std(ddof=1) / np.sqrt(5)
    return dict(mean=float(a.mean()), lower=float(a.mean()-half),
                upper=float(a.mean()+half), values=a.tolist(), n=5)


def main():
    assert Path.cwd().resolve() == ROOT
    destination = OUT / 'ARCHITECTURE_GEOMETRY.json'
    assert not destination.exists()
    oldlock = read(ROOT / 'primary_resolution_2026-11-15/LOCK.json')
    manifest = ROOT / 'results/main_fits_v1/SUMMARY.json'
    assert sha(manifest) == oldlock['hashes'][str(manifest.relative_to(ROOT))]
    inventory = {str(manifest.relative_to(ROOT)): sha(manifest),
                 str(Path(__file__).relative_to(ROOT)): sha(Path(__file__)),
                 str(Path(factorize.__code__.co_filename).relative_to(ROOT)):
                     sha(Path(factorize.__code__.co_filename))}
    repair_path = ROOT / 'results/cpu_metadata_repair_v1.json'
    repair = read(repair_path)
    assert sha(repair_path) == read(manifest)['metadata_repair_sha256']
    repairs = {r['run']: r for r in repair['PCA_records_completed_and_checked']}
    fits = [r for r in read(manifest)['fits'] if r['width'] == 8
            and r['condition'] in ['low', 'high']]
    assert len(fits) == 60
    records, arrays, optimization = [], {}, []
    for fit in fits:
        f, s, condition, model = (fit[k] for k in ['fold', 'seed', 'condition', 'model'])
        run = ROOT / fit['run']
        config_path = run / 'config.json'
        assert sha(config_path) == fit['config_sha256']
        config = read(config_path)
        samples = ROOT / f'data/processed/fold_{f}/samples_seed_{s}.npz'
        assert sha(samples) == config['metadata']['sample_sha256']
        assert config['seed'] == s and config['width'] == 8 and config['epochs'] == 400
        assert config['relu'] == (model == 'relu') and config['device'] == 'cpu'
        assert sha(run / 'selected.npz') == fit['selected_sha256']
        meta = ROOT / f'data/processed/fold_{f}/manifest.json'
        assert sha(meta) == oldlock['hashes'][str(meta.relative_to(ROOT))]
        panel = read(meta)['panel_local']['cDC2']
        assert len(panel) == 20
        history_path = run / 'history.jsonl'
        history = [json.loads(x) for x in history_path.read_text().splitlines()]
        assert [h['epoch'] for h in history] == list(range(401))
        assert min(range(401), key=lambda e: history[e]['validation_mse']) == fit['best_epoch']
        for path in [config_path, samples, meta, history_path]:
            inventory[str(path.relative_to(ROOT))] = sha(path)
        views = [('selected', model, run / 'selected.npz'),
                 ('epoch400', model, run / 'checkpoint_0400.npz')]
        if model == 'linear':
            ref = run / 'pca_reference.npz'
            check_path = run / 'pca_check.json'
            assert sha(ref) == repairs[fit['run']]['pca_reference_sha256']
            assert sha(check_path) == repairs[fit['run']]['pca_json_sha256']
            check = read(check_path)
            for k in ['train_mse', 'selected_relative_excess', 'final_relative_excess']:
                assert check[k] == fit['pca_check'][k]
            Wref = np.load(ref)['W'].astype(float)
            np.testing.assert_allclose(Wref @ Wref.T, np.eye(8), atol=1e-10)
            views.append(('pca', 'pca', ref))
            optimization.append(dict(fold=f, seed=s, condition=condition,
                selected_epoch=fit['best_epoch'], **{k: check[k] for k in
                ['selected_relative_excess', 'final_relative_excess', 'cutoff_eigengap']},
                selected_train_mse=fit['selected_train_mse'],
                final_train_mse=fit['final_train_mse'], pca_train_mse=check['train_mse']))
            inventory[str(check_path.relative_to(ROOT))] = sha(check_path)
        for checkpoint, kind, path in views:
            inventory[str(path.relative_to(ROOT))] = sha(path)
            W = np.load(path)['W'].astype(float)
            assert W.shape == (8, 2000)
            geo = factorize(W)
            D, p, r = (geo[k][panel] for k in ['D', 'leverage', 'spectral_factor'])
            singular = geo['singular_values']
            assert len(singular) == 8
            np.testing.assert_allclose(geo['leverage'].sum(), 8, atol=1e-9)
            np.testing.assert_allclose(D, p*r, atol=1e-12)
            key = (kind, checkpoint, f, s, condition)
            assert key not in arrays
            arrays[key] = (D, p, r)
            records.append(dict(model=kind, checkpoint=checkpoint, fold=f, seed=s,
                condition=condition, selected_epoch=fit['best_epoch'],
                A=float(D.mean()), mean_leverage=float(p.mean()),
                mean_spectral_factor=float(r.mean()),
                singular_values=singular.tolist(),
                singular_condition=float(singular[0]/singular[-1])))
    assert len(records) == 150 and len(optimization) == 30
    summaries = []
    for model, checkpoint in [('relu', 'selected'), ('relu', 'epoch400'),
                             ('linear', 'selected'), ('linear', 'epoch400'), ('pca', 'pca')]:
        values = {name: [] for name in ['H1', 'allocation', 'spectral']}
        for seed in range(5):
            fold_values = []
            for fold in range(3):
                D0, p0, r0 = arrays[model, checkpoint, fold, seed, 'high']
                D1, p1, r1 = arrays[model, checkpoint, fold, seed, 'low']
                allocation, spectral = split_change(p0, r0, p1, r1)
                fold_values.append([(D1-D0).mean(), allocation.mean(), spectral.mean()])
            averaged = np.mean(fold_values, axis=0)
            for name, v in zip(values, averaged):
                values[name].append(v)
        summaries.append(dict(model=model, checkpoint=checkpoint,
                              **{k: ci(v) for k, v in values.items()}))
    optimization_summary = {}
    for condition in ['high', 'low']:
        group = [r for r in optimization if r['condition'] == condition]
        optimization_summary[condition] = {}
        for key in ['selected_relative_excess', 'final_relative_excess', 'selected_epoch',
                    'cutoff_eigengap']:
            a = np.array([r[key] for r in group])
            optimization_summary[condition][key] = dict(min=float(a.min()),
                median=float(np.median(a)), max=float(a.max()))
    for path, digest in inventory.items():
        assert sha(ROOT/path) == digest
    output = dict(status='complete', new_fits=0, snapshots=150, source_hashes=inventory,
        records=records, contrasts=summaries, linear_pca_optimization=optimization,
        optimization_summary=optimization_summary,
        scope='Existing five-seed exploratory architecture audit; conditional on cohort',
        limits=['PCA training-optimum receipt was verified earlier, not recomputed from expression here',
                'No functional information or causal mediation claim from geometry decomposition',
                'Selected/final results do not select a replacement H1 checkpoint or architecture'])
    with destination.open('x') as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(status=output['status'], snapshots=150, contrasts=summaries,
                         optimization_summary=optimization_summary)))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
