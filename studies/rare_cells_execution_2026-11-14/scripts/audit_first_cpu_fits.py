"""Check first completed main fits without reading hypothesis outcomes."""
import json
from pathlib import Path

import numpy as np

from build_raw_cache import ROOT, save_json, sha256
from audit_training_records import validate_history


def main():
    assert Path.cwd().resolve() == ROOT
    destination = ROOT/'results/first_cpu_fits_audit_v1.json'
    assert not destination.exists()
    base = ROOT/'results/main_fits_v1'
    lock = json.loads((base/'lock.json').read_text())
    assert lock['device'] == 'cpu' and lock['maximum_workers'] == 4
    assert lock['threads_per_worker'] == 1
    records, initial = [], None
    for name in ['f0_s0_d8_high_relu', 'f0_s0_d8_high_linear', 'f0_s0_d8_low_relu']:
        folder = base/name
        config = json.loads((folder/'config.json').read_text())
        result = json.loads((folder/'result.json').read_text())
        history = [json.loads(line) for line in (folder/'history.jsonl').read_text().splitlines()]
        assert config['device'] == 'cpu' and config['train_shape'] == [20000,2000]
        assert config['metadata']['main_lock'] == lock
        assert result['config_sha256'] == sha256(folder/'config.json')
        assert result['selected_sha256'] == sha256(folder/'selected.npz')
        details = validate_history(config, result, history)
        start = np.load(folder/'checkpoint_0000.npz')
        assert not np.count_nonzero(start['b'])
        if initial is None:
            initial = start['W'].copy()
        else:
            np.testing.assert_array_equal(start['W'], initial)
        records.append({'run': name, 'device': config['device'], **details})
    report = {'status': 'passed', 'records': records,
        'fitter_sha256': sha256(ROOT/'scripts/train_ae.py'),
        'main_lock_sha256': sha256(base/'lock.json'),
        'scope': 'first-fit integrity and pairing only; no marker geometry or held-out results'}
    save_json(destination, report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
