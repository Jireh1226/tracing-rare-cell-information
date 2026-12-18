"""Descriptive normalized angles alongside the predeclared allocation diagnostic.

D changes with direction norms as well as overlap. These summaries prevent
interpreting D, or the algebraically related off-diagonal fraction, as a
second independent piece of evidence about angles.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_raw_cache import ROOT, save_json, sha256


def cosine_matrix(W, markers):
    W = np.asarray(W, dtype=float)
    columns = W[:, markers]
    norms = np.linalg.norm(columns, axis=0)
    denominator = norms[:, None]*norms[None, :]
    cosine = np.divide(columns.T@columns, denominator,
                       out=np.full(denominator.shape, np.nan), where=denominator>0)
    return cosine, norms


def main():
    assert Path.cwd().resolve() == ROOT
    path = ROOT/'results/main_fits_v1/SUMMARY.json'
    result = json.loads(path.read_text())
    assert result['status'] == 'complete'
    out = ROOT/'results/marker_geometry_v1'
    out.mkdir(exist_ok=False)
    rows = []
    for fold in range(3):
        data = ROOT/f'data/processed/fold_{fold}'
        metadata = json.loads((data/'manifest.json').read_text())
        genes = pd.read_csv(data/'genes.csv', index_col=0)
        target, reference = metadata['panel_local']['cDC2'], metadata['panel_local']['Pre-cDC']
        indices = np.r_[target, reference]
        input_path = ROOT/f'results/analysis_v1/fold_{fold}_input_marker_correlations.npy'
        input_correlation = np.load(input_path)
        assert input_correlation.shape == (len(indices), len(indices))
        save_json(out/f'fold_{fold}_gene_order.json', {'indices': indices.tolist(),
            'genes': genes.index[indices].tolist(), 'symbols': genes.gene_symbols.iloc[indices].tolist(),
            'n_target': len(target), 'input_correlation_sha256': sha256(input_path)})
        for fit in [r for r in result['fits'] if r['fold'] == fold]:
            source = ROOT/fit['run']/'selected.npz'
            assert sha256(source) == fit['selected_sha256']
            W = np.load(source)['W']
            cosine, norms = cosine_matrix(W, indices)
            name = Path(fit['run']).name
            np.savez_compressed(out/f'{name}.npz', cosine=cosine, norms=norms,
                                input_correlation=input_correlation)
            nt = len(target)
            subsets = {'within_target': (cosine[:nt, :nt], np.triu(np.ones((nt, nt), bool), 1)),
                       'target_reference': (cosine[:nt, nt:], np.ones((nt, len(reference)), bool))}
            record = {k: fit[k] for k in ['fold', 'seed', 'width', 'width_role', 'condition', 'model']}
            record['median_target_norm'] = float(np.median(norms[:nt]))
            record['median_reference_norm'] = float(np.median(norms[nt:]))
            for label, (array, mask) in subsets.items():
                valid = array[mask & np.isfinite(array)]
                record[f'{label}_valid_pairs'] = len(valid)
                record[f'{label}_mean_cosine'] = float(valid.mean()) if len(valid) else None
                record[f'{label}_mean_absolute_cosine'] = float(np.abs(valid).mean()) if len(valid) else None
            rows.append(record)
    pd.DataFrame(rows).to_csv(out/'geometry_summary.csv', index=False)
    save_json(out/'SUMMARY.json', {'status': 'complete', 'fits': len(rows),
        'main_fits_sha256': sha256(path), 'script_sha256': sha256(Path(__file__)),
        'scope': 'descriptive angles and norms; no new thresholds, selection or primary hypothesis',
        'caution': 'D and 1-D are not independent evidence; correlated-gene pooling remains an alternative'})


if __name__ == '__main__':
    main()
