"""Stage 4 report: descriptive tables for the kidney-cancer sections, from the result files only. It decides no claim of SPEC.md.

Each comparison with a prediction of stage4/ADDENDUM.md gets the words "consistent with the prediction" or "not consistent
with it" by the rule stated there:
R1 retention (Part B): the ratio of test-section separations, 0.5% code over natural-frequency code, is within 0.15 of the
   predicted ratio in at least three of the four folds. The prediction is derived for the linear code (PCA).
R2 border (Part B): recall of border spots is below recall of interior spots in at least three of the four folds.
R3 memorisation (Part C): the fold mean of relative G of the weighted fit lies on the side of the gap threshold that its band
   predicts, in at least three of the four folds. A fold whose band is "between" is not scored.
A fold value is the mean over its three draws (for R2, recall pooled over draws and test sections).
Usage: s4_report.py --index   the predictions, from the spectra files (stage4/INDEX.json)
       s4_report.py           run checks and tables (stage4/REPORT.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

import fw
import s4_common as s4

UNITS = [(k, r) for k in range(4) for r in range(3)]
CONDS = ['F', 'A', 'AW']


def load():
    rec, ref, pool = {}, {}, {}
    for k, r in UNITS:
        p = s4.S4 / f'fits/{s4.unit_name(k, r)}/eval'
        if (p / 'EVAL_DONE.json').exists():
            for q in json.loads((p / 'RESULTS.json').read_text()):
                rec[(k, r, q['condition'], q['representation'], q['d'])] = q
    for k in range(4):
        p = s4.S4 / f'reference/fold{k}.json'
        if p.exists():
            ref[k] = json.loads(p.read_text())
        pool[k] = json.loads((s4.S4 / f'spectra/fold{k}_pool.json').read_text())
    return rec, ref, pool


def fold_means(values):
    return {k: float(np.mean([v for (f, r), v in values.items() if f == k])) for k in range(4) if sum(f == k for f, r in values) == 3}


def words(n_ok, n_folds):
    return 'incomplete' if n_folds < 4 else 'consistent with the prediction' if n_ok >= 3 else 'not consistent with it'


def comparisons(rec, ref, pool, fz):
    out = {}
    for rep in ['pca', 'relu']:
        for d in (s4.DIMS if rep == 'pca' else s4.RELU_DIMS):
            get = lambda k, r, c: rec.get((k, r, c, rep, d))
            # identification against the all-gene reference: the words of the G2 rule, with no prediction attached
            for c in CONDS:
                v = {(k, r): ref[k]['AP'] - get(k, r, c)['AP'] for k, r in UNITS if k in ref and get(k, r, c)}
                m = fold_means(v)
                word = 'incomplete' if len(m) < 4 else 'retained' if all(x <= fz['ap_margin'] for x in m.values()) else 'obscured' if all(x > fz['ap_margin'] for x in m.values()) else 'mixed'
                out[f'identification {c} {rep} d={d}'] = {'word': word, 'reference_minus_code_AP_by_fold': m, 'AP_code': float(np.mean([get(k, r, c)['AP'] for k, r in v])) if v else None,
                                                          'AP_reference': float(np.mean([ref[k]['AP'] for k, r in v])) if v else None}
            # R1: retention at 0.5% against natural frequency
            sep = lambda k, r, c: get(k, r, c)['separation']['test']['corrected']
            v = {(k, r): sep(k, r, 'A') / sep(k, r, 'F') for k, r in UNITS if get(k, r, 'A') and get(k, r, 'F') and sep(k, r, 'F') > 0}
            m = fold_means(v)
            pred = {k: pool[k]['predicted_ratio'][str(d)] for k in m}
            ok = sum(abs(m[k] - pred[k]) <= s4.RATIO_TOLERANCE for k in m)
            out[f'R1 retention {rep} d={d}'] = {'call': words(ok, len(m)), 'measured_ratio_by_fold': m, 'predicted_ratio_by_fold': pred, 'folds_within_tolerance': ok,
                                                'test_separation_by_condition': {c: float(np.mean([sep(k, r, c) for k, r in UNITS if get(k, r, c)])) for c in CONDS if any(get(k, r, c) for k, r in UNITS)}}
            # R2: border against interior spots
            for c in CONDS:
                rows = {}
                for k in range(4):
                    q = [get(k, r, c)['spatial'] for r in range(3) if get(k, r, c)]
                    if len(q) == 3:
                        rows[k] = {b: sum(x[b][0] for x in q) / sum(x[b][1] for x in q) for b in ('interior', 'border')}
                ok = sum(v['border'] < v['interior'] for v in rows.values())
                out[f'R2 border {c} {rep} d={d}'] = {'call': words(ok, len(rows)), 'recall_by_fold': rows, 'folds_border_below_interior': ok}
            # R3: memorisation of the weighted fit
            v = {(k, r): get(k, r, 'AW')['G'] / get(k, r, 'A')['G'] for k, r in UNITS if get(k, r, 'AW') and get(k, r, 'A') and get(k, r, 'AW')['G'] and get(k, r, 'A')['G']}
            m = fold_means(v)
            bands = {k: sorted({get(k, r, 'AW')['band'] for r in range(3)}) for k in m}
            scored = [k for k in m if len(bands[k]) == 1 and bands[k][0] != 'between']
            ok = sum((m[k] <= fz['gap_threshold']) == (bands[k][0] == 'safe') for k in scored)
            call = words(ok, len(m)) if len(scored) == len(m) else 'incomplete' if len(m) < 4 else 'not scored: the band of %d folds is between or differs between draws' % (len(m) - len(scored))
            out[f'R3 memorisation {rep} d={d}'] = {'call': call, 'relative_G_by_fold': m, 'band_by_fold': bands, 'folds_on_predicted_side': ok,
                                                   'index': float(np.mean([get(k, r, 'AW')['index'] for k, r in v])) if v else None}
    return out


def structure_table(rec, ref):
    rows = {}
    for k in ref:
        for s in ref[k]['spatial']['structures']:
            rows[(s['section'], s['structure'])] = {'section': s['section'], 'structure': s['structure'], 'spots': s['spots'], 'fold': k, 'called_share': {'all genes': s['called'] / s['spots']}}
    for (k, r, c, rep, d), q in rec.items():
        if rep == 'pca' and d == 50:
            for s in q['spatial']['structures']:
                rows.setdefault((s['section'], s['structure']), {'section': s['section'], 'structure': s['structure'], 'spots': s['spots'], 'fold': k, 'called_share': {}})['called_share'].setdefault(c, []).append(s['called'] / s['spots'])
    for v in rows.values():
        v['called_share'] = {c: float(np.mean(x)) for c, x in v['called_share'].items()}
    return sorted(rows.values(), key=lambda v: -v['spots'])


def run_checks(rec, ref):
    fr = json.loads((s4.S4 / 'FREEZE_HASHES.json').read_text())
    frozen = fr['files']
    changed = [p for p, h in frozen.items() if not Path(p).exists() or fw.sha(p) != h]
    used = lambda hashes: all(frozen.get(p) == h for p, h in hashes.items() if '/models_' not in p)
    rows, ok = [], True
    for k, r in UNITS:
        d = s4.S4 / f'fits/{s4.unit_name(k, r)}'
        row = {'unit': s4.unit_name(k, r), 'fits_complete': (d / 'FIT_DONE.json').exists(), 'evaluation_complete': (d / 'eval/EVAL_DONE.json').exists()}
        if row['fits_complete']:
            before, done = json.loads((d / 'BEFORE_FITTING.json').read_text()), json.loads((d / 'FIT_DONE.json').read_text())
            row.update({'fitted_after_freeze': before['utc'] > fr['utc'], 'fitted_with_frozen_files': used(before['source_hashes']),
                        'largest_pca_residual': max(x['pca_residual'] for x in done['fits']), 'gpu_seconds': done['seconds']})
            row['pca_residual_ok'] = row['largest_pca_residual'] < 1e-8
        if row['evaluation_complete']:
            row['evaluated_with_frozen_files'] = used(json.loads((d / 'eval/BEFORE_EVALUATION.json').read_text())['source_hashes'])
        ok &= all(v for v in row.values() if isinstance(v, bool))
        rows.append(row)
    return {'all_units_pass': bool(ok), 'frozen_files_unchanged': not changed, 'files_changed_since_freeze': changed, 'references_complete': len(ref),
            'references_fitted_with_frozen_files': all(used(v['source_hashes']) for v in ref.values()),
            'gpu_hours_fits': sum(x.get('gpu_seconds', 0) for x in rows) / 3600, 'units': rows}


def brief(name, v):
    f4 = lambda m: ' '.join('%.2f' % m[k] for k in sorted(m))
    if name.startswith('identification'):
        return '%-34s %-10s AP code %.3f, all genes %.3f | reference minus code by fold %s' % (name, v['word'], v['AP_code'] or float('nan'), v['AP_reference'] or float('nan'), f4(v['reference_minus_code_AP_by_fold']))
    if name.startswith('R1'):
        return '%-34s %s | measured ratio by fold %s | predicted %s | test separation %s' % (
            name, v['call'], f4(v['measured_ratio_by_fold']), f4(v['predicted_ratio_by_fold']), ' '.join('%s %.2f' % kv for kv in v['test_separation_by_condition'].items()))
    if name.startswith('R2'):
        return '%-34s %s | recall by fold, interior then border: %s' % (name, v['call'], ' | '.join('%.2f %.2f' % (x['interior'], x['border']) for _, x in sorted(v['recall_by_fold'].items())))
    return '%-34s %s | index %.2f | relative G by fold %s | bands %s' % (name, v['call'], v['index'] or float('nan'), f4(v['relative_G_by_fold']), ' '.join('/'.join(v['band_by_fold'][k]) for k in sorted(v['band_by_fold'])))


def main():
    fz = json.loads((fw.HERE / 'stage2/FROZEN_VALUES.json').read_text())
    rec, ref, pool = load()
    report = {'frozen_values': fz, 'units_evaluated': len({(k, r) for k, r, *_ in rec}), 'run_checks': run_checks(rec, ref)}
    rc = report['run_checks']
    print('Units evaluated: %d of 12 | all units pass %s | frozen files unchanged %s %s | references %d of 4, with frozen files %s | GPU-hours %.2f' % (
        report['units_evaluated'], rc['all_units_pass'], rc['frozen_files_unchanged'], rc['files_changed_since_freeze'] or '', rc['references_complete'],
        rc['references_fitted_with_frozen_files'], rc['gpu_hours_fits']))
    report['comparisons'] = comparisons(rec, ref, pool, fz)
    for prefix in ('identification', 'R1', 'R2', 'R3'):
        print()
        for name, v in report['comparisons'].items():
            if name.startswith(prefix):
                print('   ' + brief(name, v))
    report['structures'] = structure_table(rec, ref)
    print('\nStructures in test sections: spots | share of the structure called, PCA d = 50 (mean over draws)')
    for v in report['structures']:
        print('   %-10s %2d  %3d spots | %s' % (v['section'], v['structure'], v['spots'], ' '.join('%s %.2f' % (c, v['called_share'][c]) for c in ['all genes'] + CONDS if c in v['called_share'])))
    fw.write_json(s4.S4 / 'REPORT.json', report)


def index_table():
    rows, pools = [], []
    for k in range(4):
        pools.append(json.loads((s4.S4 / f'spectra/fold{k}_pool.json').read_text()))
        for r in range(3):
            sp = json.loads((s4.S4 / f'spectra/{s4.unit_name(k, r)}.json').read_text())
            for c in sp['index']:
                for d, m in sp['index'][c].items():
                    rows.append({'unit': sp['unit'], 'fold': k, 'draw': r, 'condition': c, 'd': int(d), 'loss_share': s4.SHARE_HIGH if c == 'AW' else sp['share_natural_sample'],
                                 'index': m, 'band': sp['band'][c][d], 'tau2': sp['tau2'], 'eigenvalue_unweighted_d_plus_1': sp['eigenvalues'][int(d)],
                                 'largest_safe_loss_share': sp['share_safe'][d], 'cells_needed_for_5_percent': sp['cells_needed_for_5_percent'][d]})
    fw.write_json(s4.S4 / 'INDEX.json', {'units': rows, 'folds': [{q: p[q] for q in ('fold', 'pool_spots', 'pool_marked', 'share_natural', 'predicted_separation', 'predicted_ratio', 'border')} for p in pools]})
    print('Predictions for the kidney-cancer sections. Bands: safe when m <= 0.4, unsafe when m >= 0.9.')
    for c in ('A', 'AW'):
        for d in s4.DIMS:
            q = [x for x in rows if x['condition'] == c and x['d'] == d]
            m = np.array([x['index'] for x in q])
            print('  %-3s d=%-3d loss share %.3f | index %.2f (%.2f to %.2f) | %s' % (c, d, q[0]['loss_share'], m.mean(), m.min(), m.max(),
                                                                                 ' '.join('%s %d' % (b, sum(x['band'] == b for x in q)) for b in ('safe', 'between', 'unsafe'))))
    for d in s4.DIMS:
        q = [x for x in rows if x['condition'] == 'AW' and x['d'] == d]
        print('  d=%-3d largest safe loss share for 80 spots %.4f to %.4f | spots needed for a 5%% share %.0f to %.0f' % (
            d, min(x['largest_safe_loss_share'] for x in q), max(x['largest_safe_loss_share'] for x in q), min(x['cells_needed_for_5_percent'] for x in q), max(x['cells_needed_for_5_percent'] for x in q)))
    print('  Part B, by fold: predicted separation of the leading d directions at a 0.5% share and at the natural share, and their ratio')
    for p in pools:
        ps = p['predicted_separation']
        print('    fold %d natural share %.4f | %s | border difference as a fraction of the interior difference %.2f' % (
            p['fold'], p['share_natural'], ' | '.join('d=%d: %.2f and %.2f, ratio %.2f' % (d, ps['low'][str(d)]['corrected'], ps['natural'][str(d)]['corrected'], p['predicted_ratio'][str(d)]) for d in s4.DIMS),
            p['border']['border_difference_as_fraction_of_interior']))


if __name__ == '__main__':
    if '--index' in sys.argv:
        index_table()
    else:
        main()
