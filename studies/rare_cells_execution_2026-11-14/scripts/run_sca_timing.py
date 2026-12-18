"""Outcome-blind CPU timing gate for the approved SCA secondary comparison."""
import json
import os
import resource
from pathlib import Path

import numpy as np
from scipy import sparse

from build_raw_cache import ROOT, save_json, sha256
from sca_reference import fit_sca


def main():
    assert Path.cwd().resolve() == ROOT and ROOT.stat().st_uid == os.getuid()
    out = ROOT / 'results/sca_timing_v1'
    out.mkdir(exist_ok=False)
    selected_path = ROOT / 'results/width_selection_v1/fold_0_selection.json'
    selected = json.loads(selected_path.read_text())
    widths = selected['selected_widths']
    assert len(widths) == 2 and widths[0] != widths[1]
    data = ROOT / 'data/processed/fold_0'
    samples = np.load(data / 'samples_seed_0.npz')
    x = sparse.load_npz(data / 'expression_log1p.npz')[samples['low']].toarray()
    spec = {'fold': 0, 'seed': 0, 'condition': 'low', 'widths': widths,
            'grid_fits': 60, 'multiplier': 1.5, 'cap_cpu_seconds': 4*3600,
            'selection_sha256': sha256(selected_path),
            'sample_sha256': sha256(data / 'samples_seed_0.npz'),
            'implementation_sha256': sha256(ROOT / 'scripts/sca_reference.py'),
            'note_sha256': sha256(ROOT / 'docs/SCA_IMPLEMENTATION_NOTE.md'),
            'scope': 'training expression only; no readout fitting or test outcomes'}
    save_json(out / 'spec.json', spec)
    records = []
    for width in widths:
        loadings, result = fit_sca(x, width, 0)
        np.savez_compressed(out / f'loadings_d{width}.npz', loadings=loadings)
        result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result['loadings_sha256'] = sha256(out / f'loadings_d{width}.npz')
        save_json(out / f'd{width}.json', result)
        records.append(result)
        print(json.dumps({'sca_timing_fit': width, **result}), flush=True)
    bound = 1.5 * 60 * max(r['cpu_seconds'] for r in records)
    result = {'status': 'passed' if bound <= 4*3600 else 'omit_SCA_uniformly_due_to_compute_cap',
              'estimated_total_cpu_seconds_with_buffer': bound,
              'estimated_total_wall_seconds_with_buffer': 1.5*60*max(r['wall_seconds'] for r in records),
              'records': records, 'spec_sha256': sha256(out / 'spec.json'),
              'classification_outcomes_observed': False}
    save_json(out / 'SUMMARY.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
