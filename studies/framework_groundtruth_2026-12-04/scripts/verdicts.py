"""Verdicts for the claims of SPEC.md section 7, computed from the result files and nothing else.

Usage: verdicts.py --index       index and band of every condition in every unit (the predictions), from the training-side spectra
       verdicts.py --selftest    checks the decision rules on made-up numbers
       verdicts.py               run checks of section 9, every verdict, the sensitivity checks of section 8, descriptive tables
The band edges, the gap threshold and the AP margin are read from stage2/FROZEN_VALUES.json, which FREEZE.txt hashes.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

import fw

S2 = fw.HERE / 'stage2'
UNITS = [(f, r) for f in range(4) for r in range(3)]
SHARES = {'A': .005, 'W1': .01, 'W2': .02, 'AW': .05, 'W10': .10, 'W20': .20}
COUNTS = {'N50W': 50, 'AW': 140, 'N280W': 280, 'N500W': 500}
NAMES = {'Vd2': 'Vd2+ gamma-delta T cells', 'MAIT': 'MAIT cells'}


def frozen():
    return json.loads((S2 / 'FROZEN_VALUES.json').read_text())


# ----------------------------------------------------------------------------------------------------------- decision rules
def decide(values, predicted, opposite):
    """General rule of section 7. values: {(fold, draw): number or tuple}. Supported: predicted in at least 10 of 12 units and
    the mean over draws meets the same condition in all four folds. Contradicted: the opposite in at least 10 of 12."""
    units = sorted(values)
    n_pred = sum(bool(predicted(values[u])) for u in units)
    n_opp = sum(bool(opposite(values[u])) for u in units)
    means = {f: np.mean(np.array([values[u] for u in units if u[0] == f], float), axis=0) for f in range(4) if any(u[0] == f for u in units)}
    folds_ok = len(means) == 4 and all(bool(predicted(v)) for v in means.values())
    if len(units) < 12:
        verdict = 'incomplete'
    elif n_pred >= 10 and folds_ok:
        verdict = 'supported'
    elif n_opp >= 10:
        verdict = 'contradicted'
    else:
        verdict = 'unresolved'
    return {'verdict': verdict, 'units': len(units), 'as_predicted': n_pred, 'opposite': n_opp, 'all_fold_means_as_predicted': folds_ok,
            'fold_means': {str(f): np.atleast_1d(v).tolist() for f, v in means.items()}, 'mean': np.atleast_1d(np.mean(np.array(list(values.values()), float), axis=0)).tolist()}


def decide_g2(values, margin):
    """G2 at one dimension. values: {(fold, draw): reference AP minus code AP}."""
    units = sorted(values)
    above = sum(values[u] > margin for u in units)
    means = [np.mean([values[u] for u in units if u[0] == f]) for f in range(4) if any(u[0] == f for u in units)]
    if len(units) < 12:
        verdict = 'incomplete'
    elif above >= 10 and len(means) == 4 and all(v > margin for v in means):
        verdict = 'obscured'
    elif len(units) - above >= 10:
        verdict = 'retained'
    else:
        verdict = 'unresolved'
    return {'verdict': verdict, 'units': len(units), 'above_margin': above, 'fold_means': [float(v) for v in means], 'mean': float(np.mean(list(values.values())))}


def decide_f4(items, fz):
    """F4. items: list of (index, relative G) for the weighted conditions of the 12 units of one population."""
    out = {}
    for b in ['safe', 'unsafe']:
        s = [(m, g) for m, g in items if fw.band(m, fz['m_safe'], fz['m_unsafe']) == b]
        out[b] = {'scored': len(s), 'correct': sum((g <= fz['gap_threshold']) == (b == 'safe') for m, g in s)}
    n, k = out['safe']['scored'] + out['unsafe']['scored'], out['safe']['correct'] + out['unsafe']['correct']
    rate = lambda b: out[b]['correct'] / out[b]['scored'] if out[b]['scored'] else None
    out['between'] = sum(fw.band(m, fz['m_safe'], fz['m_unsafe']) == 'between' for m, g in items)
    out['overall'] = k / n if n else None
    if rate('safe') is None or rate('unsafe') is None:
        out['verdict'] = 'unresolved'
    elif out['overall'] >= .9 and rate('safe') >= .8 and rate('unsafe') >= .8:
        out['verdict'] = 'supported'
    elif rate('safe') < .5 or rate('unsafe') < .5:
        out['verdict'] = 'contradicted'
    else:
        out['verdict'] = 'unresolved'
    return out


def combine(pca_by_population):
    """Section 7: a framework claim is supported when PCA is supported in both populations, contradicted when PCA is
    contradicted in either, unresolved otherwise."""
    v = [x['verdict'] for x in pca_by_population]
    return 'incomplete' if 'incomplete' in v else 'supported' if all(x == 'supported' for x in v) else 'contradicted' if 'contradicted' in v else 'unresolved'


# ----------------------------------------------------------------------------------------------------------------- the data
class Results:
    def __init__(self):
        self.rec, self.done = {}, []
        for target in fw.TARGETS:
            for f, r in UNITS:
                p = S2 / f'fits/{fw.unit_name(target, f, r)}/eval'
                if (p / 'EVAL_DONE.json').exists():
                    self.done.append((target, f, r))
                    for q in json.loads((p / 'RESULTS.json').read_text()):
                        self.rec[(target, f, r, q['condition'], q['representation'], q['d'])] = q
        self.ref = {}
        for target in fw.TARGETS:
            for f in range(4):
                p = S2 / f'reference/{target}_fold{f}.json'
                if p.exists():
                    self.ref[(target, f)] = json.loads(p.read_text())

    def get(self, target, u, cond, rep, d=50):
        return self.rec.get((target, u[0], u[1], cond, rep, d))

    def units(self, target, *keys):
        """Units in which every (condition, representation, d) asked for exists."""
        return [u for u in UNITS if all(self.get(target, u, *k) is not None for k in keys)]

    def gap(self, target, u, cond, rep, d=50, key='G'):
        """Gap ratio relative to the natural-frequency fit of the same unit, dimension and model (amendment 2)."""
        a, suffix = self.get(target, u, cond, rep, d), '_nogate' if cond.endswith('_nogate') else ''
        b = self.get(target, u, 'A' + suffix, 'relu' if rep == 'relu_400' else rep, d)
        if a is None or b is None or a.get(key) is None or b.get(key) is None:
            return None
        return a[key] / b[key]


def claims(R, fz, ap='AP', gkey='G', ridge='ridge_marker_mse', suffix='', weighted_rep=None):
    """Every verdict. The keyword arguments switch on one sensitivity check at a time (section 8)."""
    out = {}
    for target in fw.TARGETS:
        o = out[target] = {}
        for rep in ['pca', 'relu']:
            A, AW, N5 = 'A' + suffix, 'AW' + suffix, 'N500W' + suffix
            # G1: loss share and identification
            v = {u: R.get(target, u, AW, rep)[ap] - R.get(target, u, A, rep)[ap] for u in R.units(target, (AW, rep), (A, rep))}
            if target == 'Vd2':
                o[f'G1a {rep}'] = decide(v, lambda x: x > 0, lambda x: x <= 0)
            else:
                o[f'G1b {rep}'] = decide(v, lambda x: x <= 0, lambda x: x > 0)
            # G2: reference against the natural-frequency code at each dimension
            for d in fw.DIMS if not suffix else [50]:
                us = [u for u in R.units(target, (A, rep, d)) if (target, u[0]) in R.ref or R.get(target, u, 'A', 'pca', 200) is not None]
                def ref_ap(u):
                    if (target, u[0]) in R.ref:
                        return R.ref[(target, u[0])]['nogate' if suffix else 'all_genes'][ap]
                    return R.get(target, u, 'A', 'pca', 200)[ap]
                v = {u: ref_ap(u) - R.get(target, u, A, rep, d)[ap] for u in us}
                o[f'G2 {rep} d={d}'] = {**decide_g2(v, fz['ap_margin']), 'reference': 'all genes' if all((target, u[0]) in R.ref for u in us) else '200-dimensional PCA code',
                                        'AP_code': float(np.mean([R.get(target, u, A, rep, d)[ap] for u in us])) if us else None,
                                        'AP_reference': float(np.mean([ref_ap(u) for u in us])) if us else None}
            if suffix:
                continue
            # F1 to F3: the gap ratio along the weight, count and dimension series
            us = R.units(target, *[(c, rep) for c in SHARES])
            g = {u: [R.gap(target, u, c, rep, key=gkey) for c in SHARES] for u in us}
            v = {u: spearmanr(list(SHARES.values()), x).correlation for u, x in g.items() if None not in x}
            o[f'F1 {rep}'] = decide(v, lambda x: x >= .8, lambda x: x <= 0)
            us = R.units(target, *[(c, rep) for c in COUNTS], ('A', rep))
            g = {u: [R.gap(target, u, c, rep, key=gkey) for c in COUNTS] for u in us}
            v = {u: spearmanr(list(COUNTS.values()), x).correlation for u, x in g.items() if None not in x}
            o[f'F2 {rep}'] = decide(v, lambda x: x <= -.8, lambda x: x >= 0)
            us = R.units(target, *[(c, rep, d) for c in ['A', 'AW'] for d in [5, 10, 50]])
            v = {u: tuple(R.gap(target, u, 'AW', rep, d, key=gkey) for d in [5, 10, 50]) for u in us}
            v = {u: x for u, x in v.items() if None not in x}
            o[f'F3 {rep}'] = decide(v, lambda x: x[0] < x[2] and x[1] < x[2], lambda x: x[0] >= x[2] and x[1] >= x[2])
            # F4: frozen bands against memorisation, weighted conditions only
            items = []
            for (t, f, r, c, rp, d), q in R.rec.items():
                wrep = weighted_rep if (weighted_rep and rep == 'relu' and (t, f, r, c, weighted_rep, d) in R.rec) else rep
                if t == target and rp == wrep and c in fw.CONDITIONS and q['weighted']:
                    g = R.gap(target, (f, r), c, rp, d, key=gkey)
                    if g is not None:
                        items.append((q['index'], g))
            o[f'F4 {rep}'] = decide_f4(items, fz)
            # D1 and D2: the model's own decoder against the trained readout
            P = lambda u, c: R.get(target, u, c, rep)['primary']
            us = R.units(target, ('A', rep), ('AW', rep))
            v = {u: (P(u, 'AW')['decoder_marker_mse'] - P(u, 'A')['decoder_marker_mse']) - (P(u, 'AW')[ridge] - P(u, 'A')[ridge]) for u in us}
            o[f'D1 {rep}'] = decide(v, lambda x: x > 0, lambda x: x <= 0)
            us = R.units(target, ('A', rep), ('AW', rep), ('N500W', rep))
            v = {u: tuple(P(u, c)['decoder_marker_mse'] for c in ['N500W', 'AW', 'A']) for u in us}
            o[f'D2 {rep}'] = decide(v, lambda x: x[0] < x[1] and x[0] < x[2], lambda x: x[0] >= x[1] and x[0] >= x[2])
    if not suffix:
        out['framework claims (PCA in both populations)'] = {k: combine([out[t][f'{k} pca'] for t in fw.TARGETS]) for k in ['F1', 'F2', 'F3', 'F4']}
        out['framework claims, ReLU model'] = {k: combine([out[t][f'{k} relu'] for t in fw.TARGETS]) for k in ['F1', 'F2', 'F3', 'F4']}
    return out


# --------------------------------------------------------------------------------------------------------------- run checks
def run_checks(R, fz):
    """Section 9. Every file hashed at the freeze is compared with its present state and with the hashes each run recorded."""
    fr = json.loads((S2 / 'FREEZE_HASHES.json').read_text())['files']
    spec = str(fw.HERE / 'SPEC.md')
    changed = [p for p, h in fr.items() if not Path(p).exists() or fw.sha(p) != h]
    used_frozen = lambda hashes: all(fr.get(p) == h for p, h in hashes.items() if '/models_' not in p)   # the models did not exist at the freeze
    rows, ok = [], True
    for target in fw.TARGETS:
        for f, r in UNITS:
            d = S2 / f'fits/{fw.unit_name(target, f, r)}'
            fit, ev = d / 'FIT_DONE.json', d / 'eval/EVAL_DONE.json'
            row = {'unit': fw.unit_name(target, f, r), 'fits_complete': fit.exists(), 'evaluation_complete': ev.exists()}
            if fit.exists():
                before = json.loads((d / 'BEFORE_FITTING.json').read_text())
                done = json.loads(fit.read_text())
                row['fitted_after_freeze'] = before['utc'] > fz['frozen_utc']
                row['fitted_with_frozen_files'] = used_frozen(before['source_hashes'])
                row['largest_pca_residual'] = max(x['pca_residual'] for x in done['fits'])
                row['pca_residual_ok'] = row['largest_pca_residual'] < 1e-8
                row['gpu_seconds'] = done['seconds']
                row['relu_fits'] = sum(len(x['dims']) for x in done['fits'])
            if ev.exists():
                row['evaluated_with_frozen_files'] = used_frozen(json.loads((d / 'eval/BEFORE_EVALUATION.json').read_text())['source_hashes'])
            ok &= all(v for k, v in row.items() if isinstance(v, bool))
            rows.append(row)
    code = []
    for f in range(4):
        p = S2 / f'codepath/CODEPATH_CHECK_fold{f}.json'
        if p.exists():
            c = json.loads(p.read_text())
            code.append({'fold': f, 'passed': c['passed'], 'largest_relative_difference': c['largest_relative_difference']})
    predicted = {(x['target'], x['fold'], x['draw'], x['condition'], x['d']): x['index'] for x in json.loads((S2 / 'INDEX.json').read_text())}
    gaps = [abs(q['index'] - predicted[(t, f, r, c, d)]) / predicted[(t, f, r, c, d)] for (t, f, r, c, rep, d), q in R.rec.items() if c in fw.CONDITIONS]
    return {'all_units_pass': bool(ok), 'code_path_check': code, 'code_path_passed': bool(code) and all(c['passed'] for c in code),
            'frozen_files_unchanged': not [p for p in changed if p != spec], 'files_changed_since_freeze': changed, 'spec_amended_since_freeze': spec in changed,
            'references_complete': len(R.ref), 'references_fitted_with_frozen_files': all(used_frozen(v['source_hashes']) for v in R.ref.values()),
            'index_equals_frozen_prediction': bool(gaps) and max(gaps) < 1e-9,
            'gpu_hours_fits': sum(x.get('gpu_seconds', 0) for x in rows) / 3600, 'units': rows}


# ------------------------------------------------------------------------------------------------------------------- tables
def tables(R, fz):
    lines = []
    for target in fw.TARGETS:
        for rep in ['pca', 'relu']:
            lines.append(f'\n{NAMES[target]}, {rep}: means over units (n) | index, band | relative G, against validation donors | AP | decoder / readout marker error | precision at 50% recall at 0.5% and 5%')
            conds = [(c, 50) for c in fw.CONDITIONS] + [(c, d) for c in fw.DIM_SERIES for d in fw.DIMS if d != 50]
            for c, d in conds:
                q = [(u, R.get(target, u, c, rep, d)) for u in UNITS if R.get(target, u, c, rep, d) is not None]
                if not q:
                    continue
                g = [R.gap(target, u, c, rep, d) for u, _ in q]
                gv = [R.gap(target, u, c, rep, d, key='G_validation') for u, _ in q]
                m = float(np.mean([x['index'] for _, x in q]))
                lines.append('  %-6s d=%-3d (%2d) | %5.2f %-7s | %5.2f  %5.2f | %.3f | %6.2f / %6.2f | %.3f  %.3f' % (
                    c, d, len(q), m, fw.band(m, fz['m_safe'], fz['m_unsafe']), np.mean([x for x in g if x is not None]), np.mean([x for x in gv if x is not None]),
                    np.mean([x['AP'] for _, x in q]), np.mean([x['primary']['decoder_marker_mse'] for _, x in q]), np.mean([x['primary']['ridge_marker_mse'] for _, x in q]),
                    np.mean([x['precision_at_half_recall']['0.005'] for _, x in q]), np.mean([x['precision_at_half_recall']['0.05'] for _, x in q])))
        lines.append(f'\n{NAMES[target]}, K1 (140 random background cells at a 5% loss share, PCA, d = 50): means over units')
        q = [(R.get(target, u, 'K1', 'pca'), R.get(target, u, 'AW', 'pca'), R.get(target, u, 'A', 'pca')) for u in UNITS if R.get(target, u, 'K1', 'pca') is not None]
        if q:
            lines.append('  dimensions taken: random cells %.1f, the 140 target cells under the same weighting %.1f (expected without memorisation %.1f)' % (
                np.mean([k['leverage_group'] for k, a, b in q]), np.mean([a['leverage_group'] for k, a, b in q]), np.mean([k['leverage_expected'] for k, a, b in q])))
            lines.append('  separation of the random cells: fitted %.2f, a second random set of unseen cells %.2f | index %.2f' % (
                np.mean([k['separation']['fitted']['corrected'] for k, a, b in q]), np.mean([k['separation']['unseen']['corrected'] for k, a, b in q]), np.mean([k['index'] for k, a, b in q])))
            lines.append('  AP of the real target population: %.3f under the control weighting, %.3f at natural frequency' % (np.mean([k['AP'] for k, a, b in q]), np.mean([b['AP'] for k, a, b in q])))
    return lines


def brief(name, v):
    if 'as_predicted' in v:
        return '%-14s %-12s as predicted %2d, opposite %2d of %2d units | fold means %s | mean %s' % (
            name, v['verdict'], v['as_predicted'], v['opposite'], v['units'], ' ; '.join(' '.join('%.3f' % x for x in m) for m in v['fold_means'].values()), ' '.join('%.3f' % x for x in v['mean']))
    if 'above_margin' in v:
        return '%-14s %-12s reference minus code above the margin in %2d of %2d units | fold means %s | AP code %.3f, reference %.3f (%s)' % (
            name, v['verdict'], v['above_margin'], v['units'], ' '.join('%.3f' % x for x in v['fold_means']), v['AP_code'] or float('nan'), v['AP_reference'] or float('nan'), v['reference'])
    pct = lambda b: '%d of %d' % (v[b]['correct'], v[b]['scored'])
    return '%-14s %-12s correct overall %s | safe band %s | unsafe band %s | not scored (between) %d' % (
        name, v['verdict'], 'n/a' if v['overall'] is None else '%.0f%%' % (100 * v['overall']), pct('safe'), pct('unsafe'), v['between'])


def main():
    fz = frozen()
    R = Results()
    report = {'frozen_values': fz, 'units_evaluated': len(R.done), 'run_checks': run_checks(R, fz)}
    print('Frozen values:', fz)
    rc = report['run_checks']
    print('Units evaluated: %d of 24 | run checks: all units pass %s | code-path check passed %s | GPU-hours used by the fits %.1f' % (
        len(R.done), rc['all_units_pass'], rc['code_path_passed'], rc['gpu_hours_fits']))
    print('Frozen files unchanged: %s%s | SPEC.md amended since the freeze: %s | references: %d of 8, fitted with frozen files %s | index equals the frozen prediction: %s' % (
        rc['frozen_files_unchanged'], '' if rc['frozen_files_unchanged'] else ' ' + str(rc['files_changed_since_freeze']), rc['spec_amended_since_freeze'],
        rc['references_complete'], rc['references_fitted_with_frozen_files'], rc['index_equals_frozen_prediction']))
    variants = {'primary': {}, 'K2 gating genes removed (G1, G2 at d = 50)': {'suffix': '_nogate'}, 'K3 cells near a gate threshold dropped (G1, G2)': {'ap': 'AP_boundary_dropped'},
                'K4 400-epoch ReLU checkpoint where it exists (F4)': {'weighted_rep': 'relu_400'}, 'K5 ridge readout clipped at zero (D1)': {'ridge': 'ridge_clipped_marker_mse'},
                'K6 gap against validation donors (F1 to F4)': {'gkey': 'G_validation'}}
    for name, kw in variants.items():
        try:
            report[name] = claims(R, fz, **kw)
        except (KeyError, TypeError) as e:           # a check whose inputs do not exist yet
            report[name] = {'not available': repr(e)}
            print('\n=====', name, ': not available', repr(e))
            continue
        print('\n=====', name)
        for target in fw.TARGETS:
            print(NAMES[target])
            for k, v in report[name][target].items():
                print('   ' + brief(k, v))
        for k in ['framework claims (PCA in both populations)', 'framework claims, ReLU model']:
            if k in report[name]:
                print(k + ':', report[name][k])
    lines = tables(R, fz)
    print('\n'.join(lines))
    fw.write_json(S2 / 'VERDICTS.json', report)


def index_table():
    fz = frozen()
    rows = []
    for target in fw.TARGETS:
        for f, r in UNITS:
            sp = json.loads((S2 / f'spectra/{fw.unit_name(target, f, r)}.json').read_text())
            for c, (tkey, okey, share) in fw.CONDITIONS.items():
                n1, n = int(tkey[1:]), int(tkey[1:]) + int(okey[1:])
                ls = share if share is not None else n1 / n
                ev = np.array(sp['samples'][f'{tkey}+{okey}']['eigenvalues'])
                for d in (fw.DIMS if c in fw.DIM_SERIES else (50,)):
                    m = fw.index(ls, n1, sp['tau2'][tkey], ev, d)
                    rows.append({'target': target, 'fold': f, 'draw': r, 'condition': c, 'd': d, 'target_cells': n1, 'cells': n, 'loss_share': ls, 'weighted': share is not None,
                                 'tau2': sp['tau2'][tkey], 'eigenvalue_unweighted_d_plus_1': float(ev[d]), 'index': m, 'band': fw.band(m, fz['m_safe'], fz['m_unsafe'])})
    fw.write_json(S2 / 'INDEX.json', rows)
    print('Predictions: index and band of every condition (mean over 12 units; range; bands over units). Bands: safe <= %.2f, unsafe >= %.2f' % (fz['m_safe'], fz['m_unsafe']))
    for target in fw.TARGETS:
        print(NAMES[target])
        for c in fw.CONDITIONS:
            for d in (fw.DIMS if c in fw.DIM_SERIES else (50,)):
                q = [x for x in rows if x['target'] == target and x['condition'] == c and x['d'] == d]
                ms = np.array([x['index'] for x in q])
                bands = {b: sum(x['band'] == b for x in q) for b in ['safe', 'between', 'unsafe']}
                print('  %-6s d=%-3d %s loss share %.3f | index %.2f (%.2f to %.2f) | safe %2d between %2d unsafe %2d' % (
                    c, d, 'weighted' if q[0]['weighted'] else 'uniform ', q[0]['loss_share'], ms.mean(), ms.min(), ms.max(), bands['safe'], bands['between'], bands['unsafe']))
        s = [x for x in rows if x['target'] == target and x['condition'] == 'AW' and x['d'] == 50]
        print('  largest safe loss share for 140 cells at d = 50: %.3f to %.3f | cells needed for a 5%% share: %.0f to %.0f' % (
            min(fz['m_safe'] * .05 / x['index'] for x in s), max(fz['m_safe'] * .05 / x['index'] for x in s),
            min(140 * x['index'] / fz['m_safe'] for x in s), max(140 * x['index'] / fz['m_safe'] for x in s)))


def selftest():
    u = lambda vals: dict(zip(UNITS, vals))
    assert decide(u([1.] * 12), lambda x: x > 0, lambda x: x <= 0)['verdict'] == 'supported'
    assert decide(u([1.] * 6 + [1., 1., -.1] * 2), lambda x: x > 0, lambda x: x <= 0)['verdict'] == 'supported'           # 10 of 12, every fold mean positive
    assert decide(u([1.] * 10 + [-1.] * 2), lambda x: x > 0, lambda x: x <= 0)['verdict'] == 'unresolved'                # 10 of 12, one fold mean negative
    assert decide(u([1.] * 3 + [1., 1., -.1] * 3), lambda x: x > 0, lambda x: x <= 0)['verdict'] == 'unresolved'          # 9 of 12
    assert decide(u([1., 1., 1.] * 3 + [1., -3., 1.]), lambda x: x > 0, lambda x: x <= 0)['verdict'] == 'unresolved'      # 11 of 12, one fold mean negative
    assert decide(u([-1.] * 10 + [1.] * 2), lambda x: x > 0, lambda x: x <= 0)['verdict'] == 'contradicted'
    assert decide(dict(list(u([1.] * 12).items())[:11]), lambda x: x > 0, lambda x: x <= 0)['verdict'] == 'incomplete'
    t = u([(1., 1.1, 2.)] * 11 + [(2., 1., 1.5)])
    assert decide(t, lambda x: x[0] < x[2] and x[1] < x[2], lambda x: x[0] >= x[2] and x[1] >= x[2])['verdict'] == 'supported'
    assert decide_g2(u([.2] * 12), .05)['verdict'] == 'obscured' and decide_g2(u([.01] * 11 + [.3]), .05)['verdict'] == 'retained'
    assert decide_g2(u([.2] * 6 + [.0] * 6), .05)['verdict'] == 'unresolved'
    fz = {'m_safe': .4, 'm_unsafe': .9, 'gap_threshold': 1.25}
    assert decide_f4([(.2, 1.)] * 10 + [(1.5, 2.)] * 10 + [(.6, 1.3)] * 5, fz)['verdict'] == 'supported'
    assert decide_f4([(.2, 1.)] * 10 + [(1.5, 1.1)] * 6 + [(1.5, 2.)] * 4, fz)['verdict'] == 'contradicted'
    assert decide_f4([(.2, 1.)] * 10 + [(1.5, 1.1)] * 3 + [(1.5, 2.)] * 7, fz)['verdict'] == 'unresolved'
    assert decide_f4([(.2, 1.)] * 10, fz)['verdict'] == 'unresolved'
    assert combine([{'verdict': 'supported'}, {'verdict': 'supported'}]) == 'supported' and combine([{'verdict': 'supported'}, {'verdict': 'contradicted'}]) == 'contradicted'
    assert combine([{'verdict': 'supported'}, {'verdict': 'unresolved'}]) == 'unresolved'
    print('selftest passed: 16 checks of the decision rules')


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    elif '--index' in sys.argv:
        index_table()
    else:
        main()
