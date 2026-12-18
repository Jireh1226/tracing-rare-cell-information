"""Fills report/RESULTS_STAGE4_TABLES.md from stage4/REPORT.json (local copy of the file written on Jarvis by
scripts/s4_report.py). It formats numbers and decides nothing: every word is read from the file.
Usage: python3 report/fill_results_stage4.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
R = json.loads((HERE / 'stage4/REPORT.json').read_text())
C = R['comparisons']
NAMES = {'pca': 'PCA', 'relu': 'ReLU'}
MODELS = [('pca', 5), ('pca', 10), ('pca', 50), ('relu', 5), ('relu', 50)]
CONDS = {'F': 'F, natural share', 'A': 'A, 0.5%', 'AW': 'AW, 0.5% of spots at a 5% loss share'}


def by_fold(m, fmt='%.2f'):
    return ', '.join(fmt % m[k] for k in sorted(m, key=int))


def main():
    rc = R['run_checks']
    L = ['# Stage 4 tables: spots marked as lymphoid structures in kidney-cancer sections', '',
         'Filled by `report/fill_results_stage4.py` from `stage4/REPORT.json`. Descriptive, with no verdict (SPEC section 7).',
         'Predictions and the three comparison rules were hashed before any fit (`FREEZE.txt` part 4, `stage4/ADDENDUM.md`).',
         'The label is the set of spots marked TLS in the annotation files deposited by the authors. A fold value is the',
         'mean over its three draws.', '',
         'Conditions: F fits the sections at their natural share of marked spots (2.4% to 2.9%). A fits 80 marked spots in',
         '16,000 (0.5%). AW is the A sample with the marked spots at a 5% loss share.', '',
         '## Run acceptance', '',
         '- Units evaluated: %d of 12. All run checks pass: %s. Frozen files unchanged: %s.' % (R['units_evaluated'], rc['all_units_pass'], rc['frozen_files_unchanged']),
         '- Reference fits on all genes: %d of 4, with frozen files: %s.' % (rc['references_complete'], rc['references_fitted_with_frozen_files']),
         '- GPU-hours for the fits: %.2f. Largest PCA residual: %.1e.' % (rc['gpu_hours_fits'], max(u.get('largest_pca_residual', 0) for u in rc['units'])), '',
         '## Identification on held-out sections (no prediction attached)', '',
         'Retained when reference AP minus code AP is at most %.2f in all four folds, obscured when above it in all four,' % R['frozen_values']['ap_margin'],
         'otherwise mixed.', '',
         '| Condition | Model | d | Word | AP from the code | AP from all genes | Reference minus code by fold |', '|---|---|---|---|---|---|---|']
    for c in CONDS:
        for rep, d in MODELS:
            v = C['identification %s %s d=%d' % (c, rep, d)]
            L.append('| %s | %s | %d | %s | %.3f | %.3f | %s |' % (CONDS[c], NAMES[rep], d, v['word'], v['AP_code'], v['AP_reference'], by_fold(v['reference_minus_code_AP_by_fold'], '%.3f')))
    L += ['', '## R1: retention at 0.5% against the natural share (Part B)', '',
          'Ratio of the separation on test sections, A code over F code. Consistent when the measured ratio is within 0.15 of',
          'the predicted ratio in at least three of four folds. The prediction is derived for the linear code (PCA).', '',
          '| Model | d | Call | Measured ratio by fold | Predicted ratio by fold | Folds within 0.15 | Test separation F, A, AW |', '|---|---|---|---|---|---|---|']
    for rep, d in MODELS:
        v = C['R1 retention %s d=%d' % (rep, d)]
        s = v['test_separation_by_condition']
        L.append('| %s | %d | %s | %s | %s | %d of 4 | %s |' % (NAMES[rep], d, v['call'], by_fold(v['measured_ratio_by_fold']), by_fold(v['predicted_ratio_by_fold']), v['folds_within_tolerance'],
                                                                 ', '.join('%.2f' % s[c] for c in ('F', 'A', 'AW') if c in s)))
    L += ['', '## R2: border spots against interior spots (Part B)', '',
          'Recall when the top-scoring spots of each test section are called, as many as the section has marked spots.',
          'Consistent when border recall is below interior recall in at least three of four folds.', '',
          '| Condition | Model | d | Call | Interior recall by fold | Border recall by fold | Folds with border below interior |', '|---|---|---|---|---|---|---|']
    for c in CONDS:
        for rep, d in MODELS:
            v = C['R2 border %s %s d=%d' % (c, rep, d)]
            rows = v['recall_by_fold']
            L.append('| %s | %s | %d | %s | %s | %s | %d of 4 |' % (CONDS[c], NAMES[rep], d, v['call'], by_fold({k: x['interior'] for k, x in rows.items()}), by_fold({k: x['border'] for k, x in rows.items()}), v['folds_border_below_interior']))
    L += ['', '## R3: memorisation of the weighted fit (Part C)', '',
          'Relative G is G of AW divided by G of A. Consistent when the fold mean lies on the side of %.2f that the band' % R['frozen_values']['gap_threshold'],
          'predicts in at least three of four folds. A fold whose band is "between" is not scored.', '',
          '| Model | d | Call | Index | Band by fold | Relative G by fold | Folds on the predicted side |', '|---|---|---|---|---|---|---|']
    for rep, d in MODELS:
        v = C['R3 memorisation %s d=%d' % (rep, d)]
        b = v['band_by_fold']
        scored = 'not scored' if v['call'].startswith('not scored') else '%d of 4' % v['folds_on_predicted_side']
        L.append('| %s | %d | %s | %.2f | %s | %s | %s |' % (NAMES[rep], d, v['call'], v['index'], ', '.join('/'.join(b[k]) for k in sorted(b, key=int)), by_fold(v['relative_G_by_fold']), scored))
    L += ['', '## Structures in test sections', '',
          'Share of the spots of each connected structure that are called, PCA at d = 50, mean over draws.', '',
          '| Section | Structure | Spots | Fold | All genes | F | A | AW |', '|---|---|---|---|---|---|---|---|']
    for s in R['structures']:
        cs = s['called_share']
        L.append('| %s | %d | %d | %d | %s |' % (s['section'], s['structure'], s['spots'], s['fold'], ' | '.join('%.2f' % cs[c] if c in cs else '' for c in ('all genes', 'F', 'A', 'AW'))))
    L.append('')
    (HERE / 'report/RESULTS_STAGE4_TABLES.md').write_text('\n'.join(L))
    print('wrote report/RESULTS_STAGE4_TABLES.md, %d lines' % len(L))


if __name__ == '__main__':
    main()
