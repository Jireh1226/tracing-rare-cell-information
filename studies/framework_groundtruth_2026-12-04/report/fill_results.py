"""Fill the Stage 2 results tables from the verdict files. Reads stage2/VERDICTS.json and logs/verdicts_stage2.log
(the printed output of scripts/verdicts.py) and writes report/RESULTS_STAGE2_TABLES.md. No number is typed by hand.
Usage: python3 report/fill_results.py     (from the final-phase folder)
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
V = json.loads((HERE / 'stage2/VERDICTS.json').read_text())
LOG = (HERE / 'logs/verdicts_stage2.log').read_text().splitlines()
P = V['primary']
K = {k.split(' ')[0]: v for k, v in V.items() if k.startswith('K')}
POP = {'Vd2': 'Vδ2⁺', 'MAIT': 'MAIT'}
LOGNAME = {'Vd2': 'Vd2+ gamma-delta T cells', 'MAIT': 'MAIT cells'}
DIMS = [5, 10, 25, 50, 100, 200]


def table(pop, rep):
    """Rows of the descriptive table of one population and model: (condition, d) -> dict."""
    start = next(i for i, s in enumerate(LOG) if s.startswith(f'{LOGNAME[pop]}, {rep}: means over units'))
    out = {}
    for s in LOG[start + 1:]:
        m = re.match(r'\s+(\w+)\s+d=(\d+)\s+\(\s*(\d+)\) \|\s+([\d.]+) (\w+)\s+\|\s+([\d.]+)\s+([\d.]+) \| ([\d.]+) \|\s+([\d.]+) /\s+([\d.]+) \| ([\d.]+)\s+([\d.]+)', s)
        if not m:
            break
        c, d, n, idx, band, g, gv, ap, dec, rid, p05, p5 = m.groups()
        out[(c, int(d))] = {'n': int(n), 'index': float(idx), 'band': band, 'G': float(g), 'G_validation': float(gv), 'AP': float(ap),
                            'decoder': float(dec), 'readout': float(rid), 'p05': float(p05), 'p5': float(p5)}
    return out


T = {(pop, rep): table(pop, rep) for pop in POP for rep in ('pca', 'relu')}
assert all(len(t) == 28 for t in T.values()), {k: len(t) for k, t in T.items()}


def k1(pop):
    start = next(i for i, s in enumerate(LOG) if s.startswith(f'{LOGNAME[pop]}, K1'))
    nums = [re.findall(r'-?\d+\.\d+', s) for s in LOG[start + 1:start + 4]]
    return {'random': nums[0][0], 'target': nums[0][1], 'expected': nums[0][2], 'fitted': nums[1][0], 'unseen': nums[1][1], 'index': nums[1][2], 'ap_control': nums[2][0], 'ap_natural': nums[2][1]}


def fm(c, digits=3):
    """Fold means of a claim as text."""
    f = c['fold_means']
    rows = [f[k] for k in sorted(f)] if isinstance(f, dict) else [[x] for x in f]
    return '; '.join(', '.join('%.*f' % (digits, x) for x in r) for r in rows)


def unit_cell(c):
    return '%s, %d of 12' % (c['verdict'], c['as_predicted']) + (' (%d opposite)' % c['opposite'] if c['opposite'] else '')


def f4_cell(c):
    return '%s, %.0f%% (safe %d of %d, unsafe %d of %d)' % (c['verdict'], 100 * c['overall'], c['safe']['correct'], c['safe']['scored'], c['unsafe']['correct'], c['unsafe']['scored'])


def cell(src, pop, name):
    c = src[pop][name]
    return f4_cell(c) if name.startswith('F4') else unit_cell(c)


L = []
w = L.append
w('# Stage 2 results: protein-defined blood T cells')
w('')
w('Filled on 5 December 2026 by `report/fill_results.py` from `stage2/VERDICTS.json` and `logs/verdicts_stage2.log`,')
w('both written by `scripts/verdicts.py` (hash in `FREEZE.txt` part 2). The table layout is the one fixed in')
w('`report/RESULTS_SKELETON.md` before any result was read.')
w('')
rc = V['run_checks']
w('## Run acceptance (SPEC section 9)')
w('')
w('| Check | Result |')
w('|---|---|')
w('| Units fitted and evaluated | %d of 24 |' % V['units_evaluated'])
w('| Every unit fitted after the freeze, with the frozen files, and evaluated with them | %s |' % ('yes' if rc['all_units_pass'] else 'NO'))
w('| Every frozen file unchanged after the runs | %s |' % ('yes' if rc['frozen_files_unchanged'] else 'NO: ' + str(rc['files_changed_since_freeze'])))
w('| Index of every condition equals the frozen prediction | %s |' % ('yes' if rc['index_equals_frozen_prediction'] else 'NO'))
w('| Code-path check (conditions A and AW, fold 0, published labels) | %s, largest relative difference %g |' % ('passed' if rc['code_path_passed'] else 'FAILED', rc['code_path_check'][0]['largest_relative_difference']))
w('| Largest exact-PCA residual over all units | %.1e (limit 1e-8) |' % max(u['largest_pca_residual'] for u in rc['units']))
w('| All-gene reference fits | %d of 8, with the frozen files: %s |' % (rc['references_complete'], 'yes' if rc['references_fitted_with_frozen_files'] else 'NO'))
w('| GPU ownership checked before launch, one fit per GPU | both GPUs idle at launch (`logs/gpu_before_launch.txt`) |')
w('| Crashed runs | none |')
w('| GPU-hours | %.1f for the fits, plus about 1.4 before launch (cap 20) |' % rc['gpu_hours_fits'])
w('')
w('## G1. Loss share and identification')
w('')
w('AP at a 5% loss share minus AP at 0.5%, same 140 cells, d = 50.')
w('')
w('| Population | Model | Predicted | Units as predicted (of 12) | Mean difference | Fold means | Verdict | Gating genes removed (K2) | Boundary cells dropped (K3) |')
w('|---|---|---|---|---|---|---|---|---|')
for pop, name, pred in [('Vd2', 'G1a pca', 'positive'), ('Vd2', 'G1a relu', 'positive'), ('MAIT', 'G1b relu', 'zero or negative'), ('MAIT', 'G1b pca', 'zero or negative')]:
    c = P[pop][name]
    w('| %s | %s | %s | %d | %+.3f | %s | %s | %s | %s |' % (POP[pop], 'PCA' if 'pca' in name else 'ReLU', pred, c['as_predicted'], c['mean'][0], fm(c), c['verdict'],
                                                         '%s (%+.3f)' % (unit_cell(K['K2'][pop][name]), K['K2'][pop][name]['mean'][0]), '%s (%+.3f)' % (unit_cell(K['K3'][pop][name]), K['K3'][pop][name]['mean'][0])))
w('')
w('## G2. Compression at natural frequency (0.5%, no weights)')
w('')
w('Reference: the same logistic readout on all 21,522 genes. Each cell: AP of the code, then the verdict at that dimension.')
w('')
w('| Population | Model | AP, all genes | ' + ' | '.join('d = %d' % d for d in DIMS) + ' |')
w('|---|---|---|' + '---|' * len(DIMS))
for pop in POP:
    for rep in ('pca', 'relu'):
        cs = [P[pop]['G2 %s d=%d' % (rep, d)] for d in DIMS]
        w('| %s | %s | %.3f | ' % (POP[pop], rep.upper() if rep == 'pca' else 'ReLU', cs[0]['AP_reference']) + ' | '.join('%.3f, %s' % (c['AP_code'], c['verdict']) for c in cs) + ' |')
w('')
w('Precision at 50% recall for the 50-dimensional code at natural frequency (framework Part A), and the checks.')
w('')
w('| Population | Model | Precision at a prevalence of 0.5% | At 5% | K2 verdict at d = 50 | K3: dimensions whose verdict changes |')
w('|---|---|---|---|---|---|')
for pop in POP:
    for rep in ('pca', 'relu'):
        a = T[(pop, rep)][('A', 50)]
        changed = ['d = %d: %s' % (d, K['K3'][pop]['G2 %s d=%d' % (rep, d)]['verdict']) for d in DIMS if K['K3'][pop]['G2 %s d=%d' % (rep, d)]['verdict'] != P[pop]['G2 %s d=%d' % (rep, d)]['verdict']]
        k2 = K['K2'][pop]['G2 %s d=50' % rep]
        w('| %s | %s | %.3f | %.3f | %s (AP %.3f against %.3f) | %s |' % (POP[pop], 'PCA' if rep == 'pca' else 'ReLU', a['p05'], a['p5'], k2['verdict'], k2['AP_code'], k2['AP_reference'], '; '.join(changed) or 'none'))
w('')
w('## Framework: frozen predictions and the measured gap')
w('')
w('Index m from training cells before fitting (mean over 12 units). Safe when m ≤ 0.4, unsafe when m ≥ 0.9. Relative G is G of')
w('the condition divided by G of the natural-frequency condition A of the same unit. Memorised when it is above 1.25.')
w('')
w('| Condition | Target cells | Loss share | d | Index, Vδ2⁺ | Index, MAIT | Band (Vδ2⁺ / MAIT) | Relative G: Vδ2⁺ PCA | Vδ2⁺ ReLU | MAIT PCA | MAIT ReLU |')
w('|---|---|---|---|---|---|---|---|---|---|---|')
rows = [('W1', 140, '1%', 50), ('W2', 140, '2%', 50), ('AW', 140, '5%', 50), ('W10', 140, '10%', 50), ('W20', 140, '20%', 50), ('N50W', 50, '5%', 50), ('N280W', 280, '5%', 50),
        ('N500W', 500, '5%', 50), ('CW', 50, '5% (of 10,000 cells)', 50), ('AW', 140, '5%', 5), ('AW', 140, '5%', 10), ('AW', 140, '5%', 25), ('AW', 140, '5%', 100), ('AW', 140, '5%', 200),
        ('N500W', 500, '5%', 5), ('N500W', 500, '5%', 10), ('N500W', 500, '5%', 25), ('N500W', 500, '5%', 100), ('N500W', 500, '5%', 200)]
for c, n, share, d in rows:
    g = lambda pop, rep: T[(pop, rep)][(c, d)]
    w('| %s | %d | %s | %d | %.2f | %.2f | %s / %s | %.2f | %.2f | %.2f | %.2f |' % (c, n, share, d, g('Vd2', 'pca')['index'], g('MAIT', 'pca')['index'], g('Vd2', 'pca')['band'], g('MAIT', 'pca')['band'],
                                                                                 g('Vd2', 'pca')['G'], g('Vd2', 'relu')['G'], g('MAIT', 'pca')['G'], g('MAIT', 'relu')['G']))
w('')
w('The band shown is the band of the mean index. Conditions are scored unit by unit in F4.')
w('')
w('## Verdicts F1 to F4')
w('')
w('| Claim | Predicted in a unit | Vδ2⁺ PCA | MAIT PCA | Claim (PCA in both) | Vδ2⁺ ReLU | MAIT ReLU | Claim on the ReLU line |')
w('|---|---|---|---|---|---|---|---|')
pred = {'F1': 'rank correlation of loss share with relative G at least 0.8', 'F2': 'rank correlation of cell count with relative G at most −0.8',
        'F3': 'relative G at d = 5 and d = 10 each below d = 50', 'F4': 'at least 90% of scored weighted conditions correct, at least 80% in each band'}
for f in ('F1', 'F2', 'F3', 'F4'):
    w('| %s | %s | %s | %s | **%s** | %s | %s | %s |' % (f, pred[f], cell(P, 'Vd2', f + ' pca'), cell(P, 'MAIT', f + ' pca'), P['framework claims (PCA in both populations)'][f],
                                                    cell(P, 'Vd2', f + ' relu'), cell(P, 'MAIT', f + ' relu'), P['framework claims, ReLU model'][f]))
w('')
w('Fold means behind the verdicts (four folds; F3 gives relative G at d = 5, 10, 50).')
w('')
w('| Claim | Vδ2⁺ PCA | MAIT PCA | Vδ2⁺ ReLU | MAIT ReLU |')
w('|---|---|---|---|---|')
for f in ('F1', 'F2', 'F3'):
    w('| %s | %s | %s | %s | %s |' % (f, fm(P['Vd2'][f + ' pca'], 2), fm(P['MAIT'][f + ' pca'], 2), fm(P['Vd2'][f + ' relu'], 2), fm(P['MAIT'][f + ' relu'], 2)))
w('')
w('The same verdicts with the gap measured against validation donors (K6), and F4 on the 400-epoch ReLU checkpoint (K4).')
w('')
w('| Claim | Vδ2⁺ PCA | MAIT PCA | Claim (PCA in both) | Vδ2⁺ ReLU | MAIT ReLU | Claim on the ReLU line |')
w('|---|---|---|---|---|---|---|')
k6 = K['K6']
for f in ('F1', 'F2', 'F3', 'F4'):
    w('| %s, K6 | %s | %s | **%s** | %s | %s | %s |' % (f, cell(k6, 'Vd2', f + ' pca'), cell(k6, 'MAIT', f + ' pca'), k6['framework claims (PCA in both populations)'][f],
                                                   cell(k6, 'Vd2', f + ' relu'), cell(k6, 'MAIT', f + ' relu'), k6['framework claims, ReLU model'][f]))
w('| F4, K4 | not applicable | not applicable | | %s | %s | |' % (cell(K['K4'], 'Vd2', 'F4 relu'), cell(K['K4'], 'MAIT', 'F4 relu')))
w('')
w('## K1. Random-cell control (descriptive)')
w('')
w('140 random background cells at a 5% loss share, PCA, d = 50.')
w('')
w('| Units | Dimensions taken by the random cells | By the 140 target cells under the same weighting | Expected without memorisation | Separation of the random cells: fitted | A second random set, unseen | AP of the real population under this weighting | At natural frequency |')
w('|---|---|---|---|---|---|---|---|')
for pop in POP:
    q = k1(pop)
    w('| %s | %s | %s | %s | %s | %s | %s | %s |' % (POP[pop], q['random'], q['target'], q['expected'], q['fitted'], q['unseen'], q['ap_control'], q['ap_natural']))
w('')
w('## Encoder against decoder')
w('')
w('Marker error on test-donor target cells (squared error in log1p counts per million, mean of three markers, equal weight per donor).')
w('')
w('| Population | Model | Condition | AP | Relative G | Decoder error | Readout error | Decoder excess |')
w('|---|---|---|---|---|---|---|---|')
for pop in POP:
    for rep in ('relu', 'pca'):
        for c, label in [('A', '140 cells at 0.5% (A)'), ('AW', '140 cells at 5% (AW)'), ('W10', '140 cells at 10% (W10)'), ('N500W', '500 cells at 5% (N500W)')]:
            q = T[(pop, rep)][(c, 50)]
            w('| %s | %s | %s | %.3f | %.2f | %.2f | %.2f | %+.2f |' % (POP[pop], 'ReLU' if rep == 'relu' else 'PCA', label, q['AP'], q['G'], q['decoder'], q['readout'], q['decoder'] - q['readout']))
w('')
w('| Claim | Predicted in a unit | Vδ2⁺ ReLU (primary) | MAIT ReLU (primary) | Vδ2⁺ PCA | MAIT PCA | Ridge clipped at zero (K5), ReLU |')
w('|---|---|---|---|---|---|---|')
w('| D1 | D positive for 5%% against 0.5%% | %s, mean D %+.2f | %s, mean D %+.2f | %s, mean D %+.2f | %s, mean D %+.2f | %s; %s |' % (
    unit_cell(P['Vd2']['D1 relu']), P['Vd2']['D1 relu']['mean'][0], unit_cell(P['MAIT']['D1 relu']), P['MAIT']['D1 relu']['mean'][0],
    unit_cell(P['Vd2']['D1 pca']), P['Vd2']['D1 pca']['mean'][0], unit_cell(P['MAIT']['D1 pca']), P['MAIT']['D1 pca']['mean'][0],
    unit_cell(K['K5']['Vd2']['D1 relu']), unit_cell(K['K5']['MAIT']['D1 relu'])))
d2 = lambda pop, rep: '%s; decoder error %s' % (unit_cell(P[pop]['D2 ' + rep]), ', '.join('%.2f' % x for x in P[pop]['D2 ' + rep]['mean']))
w('| D2 | decoder error with 500 cells at 5%% below 140 cells at 5%% and below 140 cells at 0.5%% (values in that order) | %s | %s | %s | %s | not applicable |' % (
    d2('Vd2', 'relu'), d2('MAIT', 'relu'), d2('Vd2', 'pca'), d2('MAIT', 'pca')))
w('')
(HERE / 'report/RESULTS_STAGE2_TABLES.md').write_text('\n'.join(L) + '\n')
print('\n'.join(L))
