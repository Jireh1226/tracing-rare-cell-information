"""Verdicts for the marrow claims M1 to M3 (SPEC.md section 7, "Stage 3 claims"; stage3/ADDENDUM.md), from the result files only.

A site counts as predicted when its mean over the three draws does. Supported: all four sites. Contradicted: the opposite in
all four. Otherwise unresolved. The band edges, the gap threshold and the AP margin are the frozen values of Stage 2.
Usage: s3_verdicts.py --index     index and band of every condition in every unit (the predictions), from the spectra files
       s3_verdicts.py --selftest  checks the site rule on made-up numbers
       s3_verdicts.py             run checks, verdicts and descriptive tables
"""
import json
import sys
from pathlib import Path

import numpy as np

import fw
import s3_common as s3

UNITS = [(k, r) for k in range(4) for r in range(3)]


def site_rule(values, predicted, opposite):
    """values: {(fold, draw): number}. Site means over draws; supported when predicted in all four sites, contradicted when
    the opposite in all four."""
    means = {k: float(np.mean([v for (f, r), v in values.items() if f == k])) for k in range(4) if any(f == k for f, r in values)}
    complete = len(values) == 12 and len(means) == 4
    n_pred, n_opp = sum(bool(predicted(v)) for v in means.values()), sum(bool(opposite(v)) for v in means.values())
    verdict = 'incomplete' if not complete else 'supported' if n_pred == 4 else 'contradicted' if n_opp == 4 else 'unresolved'
    return {'verdict': verdict, 'sites_as_predicted': n_pred, 'sites_opposite': n_opp, 'site_means': {s3.SITES[k]: v for k, v in means.items()},
            'units_as_predicted': sum(bool(predicted(v)) for v in values.values()), 'units': len(values)}


def load():
    rec, ref = {}, {}
    for k, r in UNITS:
        p = s3.S3 / f'fits/{s3.unit_name(k, r)}/eval'
        if (p / 'EVAL_DONE.json').exists():
            for q in json.loads((p / 'RESULTS.json').read_text()):
                rec[(k, r, q['condition'], q['representation'], q['d'])] = q
    for k in range(4):
        p = s3.S3 / f'reference/{s3.SITES[k]}.json'
        if p.exists():
            ref[k] = json.loads(p.read_text())
    return rec, ref


def relative_gap(rec, k, r, cond, rep, d):
    a, b = rec.get((k, r, cond, rep, d)), rec.get((k, r, 'N', rep, d))
    if a is None or b is None or a['G'] is None or b['G'] is None:
        return None
    return a['G'] / b['G']


def claims(rec, ref, fz):
    out = {}
    for rep in ['pca', 'relu']:
        # M1: the frozen bands classify the weighted conditions of each site
        share, detail = {}, {'safe': [0, 0], 'unsafe': [0, 0], 'between': 0}
        for k, r in UNITS:
            scored = correct = 0
            for (kk, rr, c, rp, d), q in rec.items():
                if (kk, rr, rp) != (k, r, rep) or not q['weighted']:
                    continue
                g = relative_gap(rec, k, r, c, rep, d)
                if q['band'] == 'between' or g is None:
                    detail['between'] += 1
                    continue
                ok = (g <= fz['gap_threshold']) == (q['band'] == 'safe')
                scored, correct = scored + 1, correct + ok
                detail[q['band']][0] += ok
                detail[q['band']][1] += 1
            if scored:
                share[(k, r)] = correct / scored
        enough = all(rec[key]['unseen_target_cells'] >= s3.MIN_UNSEEN_TARGET for key in rec)
        out[f'M1 {rep}'] = {**site_rule(share, lambda v: v >= .9, lambda v: v < .5), 'correct_and_scored': {b: detail[b] for b in ('safe', 'unsafe')},
                            'not_scored_between': detail['between'], 'every_unit_has_50_unseen_target_cells': bool(enough)}
        if not enough and out[f'M1 {rep}']['verdict'] in ('supported', 'contradicted'):
            out[f'M1 {rep}']['verdict'] = 'unresolved'
        # M2: the G2 rule at each dimension, reference on all genes
        for d in s3.DIMS:
            v = {(k, r): ref[k]['AP'] - rec[(k, r, 'N', rep, d)]['AP'] for k, r in UNITS if k in ref and (k, r, 'N', rep, d) in rec}
            m = site_rule(v, lambda x: x > fz['ap_margin'], lambda x: x <= fz['ap_margin'])
            m['verdict'] = {'supported': 'obscured', 'contradicted': 'retained'}.get(m['verdict'], m['verdict'])
            m['AP_code'] = float(np.mean([rec[(k, r, 'N', rep, d)]['AP'] for k, r in v])) if v else None
            m['AP_reference'] = float(np.mean([ref[k]['AP'] for k, r in v])) if v else None
            out[f'M2 {rep} d={d}'] = m
        # M3: D for the 5% loss share against natural frequency at d = 50
        P = lambda k, r, c: rec[(k, r, c, rep, 50)]['primary']
        v = {(k, r): (P(k, r, 'W')['decoder_marker_mse'] - P(k, r, 'N')['decoder_marker_mse']) - (P(k, r, 'W')['ridge_marker_mse'] - P(k, r, 'N')['ridge_marker_mse'])
             for k, r in UNITS if (k, r, 'W', rep, 50) in rec and (k, r, 'N', rep, 50) in rec}
        out[f'M3 {rep}'] = site_rule(v, lambda x: x > 0, lambda x: x <= 0)
    return out


def run_checks(rec, ref):
    fr = json.loads((s3.S3 / 'FREEZE_HASHES.json').read_text())
    frozen = fr['files']
    changed = [p for p, h in frozen.items() if not Path(p).exists() or fw.sha(p) != h]
    used = lambda hashes: all(frozen.get(p) == h for p, h in hashes.items() if '/models_' not in p)
    rows, ok = [], True
    for k, r in UNITS:
        d = s3.S3 / f'fits/{s3.unit_name(k, r)}'
        row = {'unit': s3.unit_name(k, r), 'fits_complete': (d / 'FIT_DONE.json').exists(), 'evaluation_complete': (d / 'eval/EVAL_DONE.json').exists()}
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
    extra = ''
    if 'AP_code' in v:
        extra = ' | AP code %.3f, all genes %.3f' % (v['AP_code'] or float('nan'), v['AP_reference'] or float('nan'))
    if 'correct_and_scored' in v:
        extra = ' | safe %d of %d, unsafe %d of %d, not scored %d' % (*v['correct_and_scored']['safe'], *v['correct_and_scored']['unsafe'], v['not_scored_between'])
    return '%-14s %-12s sites as predicted %d, opposite %d of 4 | site means %s | units as predicted %d of %d%s' % (
        name, v['verdict'], v['sites_as_predicted'], v['sites_opposite'], ' '.join('%.3f' % x for x in v['site_means'].values()), v['units_as_predicted'], v['units'], extra)


def tables(rec):
    lines = []
    for rep in ['pca', 'relu']:
        lines.append(f'\nMarrow cDC2, {rep}: means over units (n) | loss share | index, bands over units | relative G | AP | decoder / readout marker error')
        for c, d in [(c, d) for c in ['N', 'W'] for d in s3.DIMS] + [(f'S{d}', d) for d in s3.DIMS]:
            q = [(k, r, rec[(k, r, c, rep, d)]) for k, r in UNITS if (k, r, c, rep, d) in rec]
            if not q:
                continue
            g = [relative_gap(rec, k, r, c, rep, d) for k, r, _ in q]
            bands = ' '.join('%s %d' % (b, sum(x['band'] == b for _, _, x in q)) for b in ('safe', 'between', 'unsafe') if any(x['band'] == b for _, _, x in q))
            lines.append('  %-5s d=%-3d (%2d) | %.4f | %5.2f %-22s | %5.2f | %.3f | %6.3f / %6.3f' % (
                c, d, len(q), np.mean([x['loss_share'] for _, _, x in q]), np.mean([x['index'] for _, _, x in q]), bands, np.mean([x for x in g if x is not None]),
                np.mean([x['AP'] for _, _, x in q]), np.mean([x['primary']['decoder_marker_mse'] for _, _, x in q]), np.mean([x['primary']['ridge_marker_mse'] for _, _, x in q])))
    return lines


def main():
    fz = json.loads((fw.HERE / 'stage2/FROZEN_VALUES.json').read_text())
    rec, ref = load()
    report = {'frozen_values': fz, 'units_evaluated': len({(k, r) for k, r, *_ in rec}), 'run_checks': run_checks(rec, ref)}
    rc = report['run_checks']
    print('Units evaluated: %d of 12 | all units pass %s | frozen files unchanged %s %s | references %d of 4, with frozen files %s | GPU-hours %.2f' % (
        report['units_evaluated'], rc['all_units_pass'], rc['frozen_files_unchanged'], rc['files_changed_since_freeze'] or '', rc['references_complete'],
        rc['references_fitted_with_frozen_files'], rc['gpu_hours_fits']))
    report['claims'] = claims(rec, ref, fz)
    for name, v in report['claims'].items():
        print('   ' + brief(name, v))
    print('\n'.join(tables(rec)))
    fw.write_json(s3.S3 / 'VERDICTS.json', report)


def index_table():
    rows = []
    for k, r in UNITS:
        sp = json.loads((s3.S3 / f'spectra/{s3.unit_name(k, r)}.json').read_text())
        for c in sp['index']:
            for d, m in sp['index'][c].items():
                share = sp['share_natural'] if c == 'N' else s3.SHARE_HIGH if c == 'W' else sp['share_safe'][d]
                rows.append({'unit': sp['unit'], 'fold': k, 'draw': r, 'test_site': s3.SITES[k], 'condition': c, 'd': int(d), 'loss_share': share, 'weighted': c != 'N' and share > sp['share_natural'],
                             'index': m, 'band': sp['band'][c][d], 'tau2': sp['tau2'], 'eigenvalue_unweighted_d_plus_1': sp['eigenvalues'][int(d)]})
    fw.write_json(s3.S3 / 'INDEX.json', rows)
    print('Predictions for the marrow units (mean over 12 units; range). Bands: safe when m <= 0.4, unsafe when m >= 0.9.')
    for c, d in [(c, d) for c in ['N', 'W'] for d in s3.DIMS] + [(f'S{d}', d) for d in s3.DIMS]:
        q = [x for x in rows if x['condition'] == c and x['d'] == d]
        m, s = np.array([x['index'] for x in q]), np.array([x['loss_share'] for x in q])
        print('  %-5s d=%-3d loss share %.4f (%.4f to %.4f) | index %.2f (%.2f to %.2f) | %s' % (
            c, d, s.mean(), s.min(), s.max(), m.mean(), m.min(), m.max(), ' '.join('%s %d' % (b, sum(x['band'] == b for x in q)) for b in ('safe', 'between', 'unsafe'))))
    need = [json.loads((s3.S3 / f'spectra/{s3.unit_name(k, r)}.json').read_text())['cells_needed_for_5_percent'] for k, r in UNITS]
    print('  distinct cells needed for a 5%% loss share: %s' % ' | '.join('d=%d: %.0f to %.0f' % (d, min(x[str(d)] for x in need), max(x[str(d)] for x in need)) for d in s3.DIMS))


def selftest():
    u = lambda vals: dict(zip(UNITS, vals))
    pos, neg = (lambda v: v > 0), (lambda v: v <= 0)
    assert site_rule(u([1.] * 12), pos, neg)['verdict'] == 'supported'
    assert site_rule(u([1., 1., -1.] * 4), pos, neg)['verdict'] == 'supported'              # every site mean positive
    assert site_rule(u([1.] * 9 + [1., -3., 1.]), pos, neg)['verdict'] == 'unresolved'       # one site mean negative
    assert site_rule(u([-1.] * 12), pos, neg)['verdict'] == 'contradicted'
    assert site_rule(dict(list(u([1.] * 12).items())[:11]), pos, neg)['verdict'] == 'incomplete'
    print('selftest passed: 5 checks of the site rule')


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    elif '--index' in sys.argv:
        index_table()
    else:
        main()
