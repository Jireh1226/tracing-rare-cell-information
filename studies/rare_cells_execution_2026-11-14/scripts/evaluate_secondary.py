"""Held-out secondary analysis after the complete validation-only selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_raw_cache import ROOT, save_json, sha256
from readouts import ap_with_null
from summarize_results import interval


def main():
    assert Path.cwd().resolve() == ROOT
    source = ROOT/'results/secondary_selection_v1/SUMMARY.json'
    selected = json.loads(source.read_text())
    out = ROOT/'results/secondary_analysis_v1'
    out.mkdir(exist_ok=False)
    if selected['status'] == 'omitted_by_predeclared_resource_gate':
        save_json(out/'SUMMARY.json', {'status': 'not_evaluated_resource_gate',
            'selection_sha256': sha256(source), 'reason': selected['timing_gate']})
        return
    assert selected['status'] == 'complete' and len(selected['records']) == 60
    main_source = ROOT/'results/analysis_v1/RESULTS.json'
    main = json.loads(main_source.read_text())
    lookup = {r['run']: r for r in main['records']}
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    target = (obs.AuthorCellType == 'cDC2').to_numpy()
    related = obs.AuthorCellType.isin(['cDC2', 'Pre-cDC']).to_numpy()
    donors = obs.donor_id.to_numpy()
    sca = {(r['fold'], r['seed'], r['condition'], r['width_role']): r
           for r in selected['sca_records']}
    rows = []
    for record in selected['records']:
        folder = ROOT/record['folder']
        assert sha256(folder/'selection.json') == record['selection_sha256']
        selection = json.loads((folder/'selection.json').read_text())
        score_lookup = {}
        for arm, values in selection['arms'].items():
            path = folder/values['score_file']
            assert sha256(path) == values['scores_sha256']
            score_lookup[arm] = np.load(path)['scores']
        sr = sca.get((record['fold'], record['seed'], record['condition'], record['width_role']))
        if sr:
            path = ROOT/sr['folder']/'scores.npz'
            assert sha256(path) == sr['scores_sha256']
            score_lookup['SCA_MLP'] = np.load(path)['mlp']
        parts = np.load(ROOT/f'data/processed/fold_{record["fold"]}/partitions.npz')
        main_record = lookup[record['source_run']]
        for donor, detail in main_record['donors'].items():
            rr = parts['test'][(donors[parts['test']] == donor) & related[parts['test']]]
            permutation_seed = 100000+int(donor.split('BM')[-1])
            fixed = {k: record[k] for k in ['fold', 'seed', 'condition', 'width_role', 'width']}
            fixed['donor'] = donor
            for family, scores in score_lookup.items():
                measured = ap_with_null(target[rr], scores[rr], permutation_seed)
                rows.append(fixed | {'arm': family, **measured})
            for family, key in [('original_linear', 'linear'), ('original_MLP', 'mlp')]:
                rows.append(fixed | {'arm': family, **detail['identification'][key]})
    frame = pd.DataFrame(rows)
    frame.to_csv(out/'donor_scores.csv', index=False)
    grouped = frame.groupby(['width_role', 'condition', 'seed', 'arm'], sort=True)
    assert (grouped.donor.nunique() == 8).all()
    seed = grouped[['AP', 'AP_minus_shuffle']].mean().reset_index()
    seed.to_csv(out/'seed_summaries.csv', index=False)
    summaries = {}
    for role in ['primary', 'sensitivity']:
        for condition in ['high', 'low']:
            data = seed[(seed.width_role == role) & (seed.condition == condition)]
            pivot = data.pivot(index='seed', columns='arm', values='AP').sort_index()
            assert pivot.shape[0] == 5 and np.isfinite(pivot.to_numpy()).all()
            comparisons = [('sparse', 'original_linear'), ('sparse', 'dense'),
                           ('sparse', 'random_sparse'), ('dense', 'random_dense'),
                           ('original_MLP', 'original_linear')]
            if 'SCA_MLP' in pivot.columns:
                comparisons.append(('SCA_MLP', 'original_MLP'))
            summaries[f'{role}_{condition}'] = {
                'AP': {arm: interval(pivot[arm]) for arm in pivot.columns},
                'paired_differences': {f'{a}_minus_{b}': interval(pivot[a]-pivot[b]) for a, b in comparisons}}
    save_json(out/'SUMMARY.json', {'status': 'complete', 'comparisons': summaries,
        'selection_sha256': sha256(source), 'main_analysis_sha256': sha256(main_source),
        'scope': 'secondary only; donor-equal means and five-seed intervals conditional on observed donors; no primary rescue'})
    lines = ['# Secondary accessibility comparisons', '',
        'Each contrast uses the same labels, held-out donors and validation budget. '
        'These are secondary measurements and do not replace H1 or H2.', '']
    for key, data in summaries.items():
        lines += [f'## {key}', '']
        for name, ci in data['paired_differences'].items():
            lines.append(f"- {name}: {ci['mean']:.5f} [{ci['low']:.5f}, {ci['high']:.5f}].")
        lines.append('')
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'secondary_analysis_complete': True, 'donor_rows': len(rows)}), flush=True)


if __name__ == '__main__':
    main()
