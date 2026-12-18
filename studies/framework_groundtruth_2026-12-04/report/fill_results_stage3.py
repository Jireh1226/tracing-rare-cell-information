"""Fills report/RESULTS_STAGE3_TABLES.md from stage3/VERDICTS.json and logs/verdicts_stage3.log (local copies of the files
written on Jarvis by scripts/s3_verdicts.py). It formats numbers and decides nothing: every verdict is read from the file.
Usage: python3 report/fill_results_stage3.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
V = json.loads((HERE / 'stage3/VERDICTS.json').read_text())
LOG = (HERE / 'logs/verdicts_stage3.log').read_text().splitlines()
DIMS = (5, 10, 50, 200)
NAMES = {'pca': 'PCA', 'relu': 'ReLU'}
ROW = re.compile(r'^\s+(\S+)\s+d=(\d+)\s+\(\s*(\d+)\)\s+\|\s+([\d.]+)\s+\|\s+([\d.]+)\s+(.*?)\s*\|\s+(\S+)\s+\|\s+([\d.]+)\s+\|\s+([\d.]+)\s+/\s+([\d.]+)')


def tables():
    out, rep = {}, None
    for line in LOG:
        m = re.match(r'^Marrow cDC2, (\w+):', line)
        if m:
            rep = m.group(1)
            continue
        m = ROW.match(line)
        if m and rep:
            c, d, n, share, index, bands, g, ap, dec, rdg = m.groups()
            out[(rep, c, int(d))] = {'n': int(n), 'share': float(share), 'index': float(index), 'bands': bands.strip(), 'g': float(g), 'ap': float(ap), 'dec': float(dec), 'rdg': float(rdg)}
    return out


def means(v, fmt='%.2f'):
    return ', '.join(fmt % x for x in v['site_means'].values())


def main():
    rc, cl, t = V['run_checks'], V['claims'], tables()
    L = ['# Stage 3 tables: cDC2 in bone marrow, defined by surface protein', '',
         'Filled by `report/fill_results_stage3.py` from `stage3/VERDICTS.json` and `logs/verdicts_stage3.log`.',
         'Predictions, gate, samples and rules were hashed before any marrow fit (`FREEZE.txt` part 3, `stage3/ADDENDUM.md`).',
         'A site value is the mean over its three draws. Supported: as predicted in all four sites. Contradicted: the',
         'opposite in all four. Otherwise unresolved.', '',
         '## Run acceptance', '',
         '- Units evaluated: %d of 12. All run checks pass: %s. Frozen files unchanged: %s.' % (V['units_evaluated'], rc['all_units_pass'], rc['frozen_files_unchanged']),
         '- Reference fits on all genes: %d of 4, with frozen files: %s.' % (rc['references_complete'], rc['references_fitted_with_frozen_files']),
         '- GPU-hours for the fits: %.2f (cap 5). Largest PCA residual: %.1e.' % (rc['gpu_hours_fits'], max(u.get('largest_pca_residual', 0) for u in rc['units'])), '',
         '## M1: the frozen bands classify the weighted marrow conditions', '',
         'Share of scored weighted conditions on the side of relative G = %.2f that the band predicts. A site is as' % V['frozen_values']['gap_threshold'],
         'predicted when its mean is at least 90%, and the opposite when it is under 50%. PCA gives the verdict of the claim.', '',
         '| Model | Verdict | Site means (site1 to site4) | Units at 90% or more | Safe band correct | Unsafe band correct | Not scored |', '|---|---|---|---|---|---|---|']
    for rep in NAMES:
        v = cl['M1 %s' % rep]
        s, u = v['correct_and_scored']['safe'], v['correct_and_scored']['unsafe']
        L.append('| %s | %s | %s | %d of %d | %d of %d | %d of %d | %d |' % (NAMES[rep], v['verdict'], ', '.join('%.0f%%' % (100 * x) for x in v['site_means'].values()), v['units_as_predicted'], v['units'], s[0], s[1], u[0], u[1], v['not_scored_between']))
    L += ['', 'Every unit has at least 50 unseen gated cells: %s.' % cl['M1 pca']['every_unit_has_50_unseen_target_cells'], '',
          '## Conditions: prediction and measurement (means over 12 units)', '',
          'N natural frequency (0.5%), W 5% loss share, S largest safe loss share at that dimension. Relative G is G of the',
          'condition divided by G of N in the same unit, dimension and model. Marker error is on gated cells of the test site.', '']
    for rep in NAMES:
        L += ['**%s**' % NAMES[rep], '', '| Condition | d | Loss share | Index | Band (units) | Relative G | AP | Decoder error | Readout error |', '|---|---|---|---|---|---|---|---|---|']
        for c, d in [(c, d) for c in ('N', 'W') for d in DIMS] + [('S%d' % d, d) for d in DIMS]:
            q = t.get((rep, c, d))
            if q:
                L.append('| %s | %d | %.2f%% | %.2f | %s | %.2f | %.3f | %.2f | %.2f |' % (c[0], d, 100 * q['share'], q['index'], q['bands'], q['g'], q['ap'], q['dec'], q['rdg']))
        L.append('')
    L += ['## M2: identification at natural frequency against all genes', '',
          'A site is obscured at d when reference AP minus code AP is above %.2f.' % V['frozen_values']['ap_margin'], '',
          '| Model | d | Verdict | AP from the code | AP from all genes | Reference minus code by site | Sites obscured |', '|---|---|---|---|---|---|---|']
    for rep in NAMES:
        for d in DIMS:
            v = cl['M2 %s d=%d' % (rep, d)]
            L.append('| %s | %d | %s | %.3f | %.3f | %s | %d of 4 |' % (NAMES[rep], d, v['verdict'], v['AP_code'], v['AP_reference'], means(v, '%.3f'), v['sites_as_predicted']))
    L += ['', '## M3: D at d = 50, the 5% fit against the natural-frequency fit', '',
          'D is the change in decoder error minus the change in readout error. The ReLU model is the primary line.', '',
          '| Model | Verdict | D by site | Units with D above 0 | Decoder error N, W | Readout error N, W |', '|---|---|---|---|---|---|']
    for rep in ('relu', 'pca'):
        v, n, w = cl['M3 %s' % rep], t.get((rep, 'N', 50)), t.get((rep, 'W', 50))
        L.append('| %s | %s | %s | %d of %d | %.2f, %.2f | %.2f, %.2f |' % (NAMES[rep], v['verdict'], means(v), v['units_as_predicted'], v['units'], n['dec'], w['dec'], n['rdg'], w['rdg']))
    m1 = cl['M1 pca']['verdict']
    L += ['', '## Form of the guidance (SPEC section 7)', '',
          'F2, F3, F4 and D2 are supported in blood, with F3 and F4 sensitive to the validation-donor check (K6), and M1 is %s in marrow. %s' % (
              m1, 'The report states the two rules of section 4 as guidance tested in two tissues.' if m1 == 'supported'
              else 'By the table of SPEC section 7 the report states the rules as calibrated on one data set. The row reads "calibrated on one data set and untested elsewhere". Marrow was run, so its result is given beside the rules: with PCA, conditions called safe were below the gap threshold in %d of %d cases and conditions called unsafe were above it in %d of %d.' % (
                  *cl['M1 pca']['correct_and_scored']['safe'], *cl['M1 pca']['correct_and_scored']['unsafe']) if m1 == 'unresolved'
              else 'The table of SPEC section 7 has no row for this case, so the wording is decided with a dated entry in section 14.'), '']
    (HERE / 'report/RESULTS_STAGE3_TABLES.md').write_text('\n'.join(L))
    print('wrote report/RESULTS_STAGE3_TABLES.md, %d lines, %d table rows parsed' % (len(L), len(t)))


if __name__ == '__main__':
    main()
