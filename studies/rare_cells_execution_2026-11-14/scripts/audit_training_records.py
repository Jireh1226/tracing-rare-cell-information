"""Audit saved optimization records, source locks and paired initializations."""
import json
from pathlib import Path

import numpy as np

from build_raw_cache import ROOT, save_json, sha256


def validate_history(config, result, history):
    epochs = config['epochs']
    assert len(history) == epochs+1
    assert [r['epoch'] for r in history] == list(range(epochs+1))
    losses = np.asarray([[r['train_mse'], r['validation_mse']] for r in history])
    assert np.isfinite(losses).all() and (losses >= 0).all()
    chosen = int(np.argmin(losses[:, 1]))
    assert result['best_epoch'] == chosen
    np.testing.assert_allclose(result['best_validation_mse'], losses[chosen, 1], atol=1e-13, rtol=0)
    np.testing.assert_allclose(result['selected_train_mse'], losses[chosen, 0], atol=1e-13, rtol=0)
    np.testing.assert_allclose(result['final_train_mse'], losses[-1, 0], atol=1e-13, rtol=0)
    expected_steps = epochs*int(np.ceil(config['train_shape'][0]/config['batch']))
    assert result['steps'] == expected_steps
    return {'epochs': epochs, 'steps': expected_steps, 'selected_epoch': chosen,
            'selected_at_last_epoch': chosen == epochs}


def main():
    assert Path.cwd().resolve() == ROOT
    destination = ROOT/'results/training_record_audit_v1.json'
    if destination.exists():
        raise RuntimeError('Audit already exists; preserve it')
    source = ROOT/'results/main_fits_v1/SUMMARY.json'
    fitted = json.loads(source.read_text())
    assert fitted['status'] == 'complete' and len(fitted['fits']) == 135
    paired, records = {}, []
    for fit in fitted['fits']:
        folder = ROOT/fit['run']
        config = json.loads((folder/'config.json').read_text())
        result = json.loads((folder/'result.json').read_text())
        history = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
        assert sha256(folder/'config.json') == result['config_sha256']
        assert sha256(folder/'selected.npz') == result['selected_sha256'] == fit['selected_sha256']
        assert config['metadata']['main_lock'] == fitted['lock']
        assert config['source_hashes']['train_ae.py'] == fitted['lock']['fitter_sha256']
        assert config['source_hashes']['study_core.py'] == fitted['lock']['core_sha256']
        assert config['width'] == fit['width'] and config['seed'] == fit['seed']
        assert config['relu'] == (fit['model'] == 'relu')
        assert config['train_shape'] == [20000, 2000]
        sample_path = ROOT/f'data/processed/fold_{fit["fold"]}/samples_seed_{fit["seed"]}.npz'
        assert config['metadata']['sample_sha256'] == sha256(sample_path)
        details = validate_history(config, result, history)
        initial = np.load(folder/'checkpoint_0000.npz')
        assert np.count_nonzero(initial['b']) == 0
        key = (fit['fold'], fit['seed'], fit['width'])
        if key in paired:
            np.testing.assert_array_equal(initial['W'], paired[key])
        else:
            paired[key] = initial['W'].copy()
        records.append({'run': fit['run'], **details})
    save_json(destination, {'status': 'passed', 'n_fits': len(records),
        'paired_initialization_groups': len(paired), 'records': records,
        'main_fits_sha256': sha256(source), 'script_sha256': sha256(Path(__file__)),
        'scope': 'saved-record and source audit; no claim of global nonconvex convergence'})
    print(json.dumps({'training_record_audit': 'passed', 'n_fits': len(records)}), flush=True)


if __name__ == '__main__':
    main()
