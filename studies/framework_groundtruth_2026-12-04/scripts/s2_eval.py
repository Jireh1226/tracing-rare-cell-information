"""Stage 2 evaluation (SPEC.md sections 3 and 6): every outcome for the saved models of one unit. CPU only.

Nothing here feeds back into fitting or selection. Test donors are read here and only here.
Usage: s2_eval.py protein TARGET FOLD DRAW
       s2_eval.py published gdT FOLD 0        code-path check: compares conditions A and AW with the saved Step 2 results
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

import fw
from common import meta, fold, marker_index, DATA, RAR
from s1_marker_input import arrays, fit_ridge, dmse                 # existing ridge readout and its selection rule
from s2_rarity_grid import evaluate, classify                       # existing evaluation of Step 2 and its logistic readout

PREVALENCES = (.005, .05)


def donor_mean(e, donors):
    return float(np.mean([e[donors == k].mean() for k in np.unique(donors)]))


def identification(p, y, donors, near):
    """AP per test donor (equal weight), the same with cells near a gate threshold dropped (K3), and Part A of the framework:
    precision at 50% recall at fixed prevalences, from each donor's false-positive rate at that recall."""
    out = {'AP_by_donor': {}, 'AP_boundary_dropped_by_donor': {}, 'false_positive_rate_at_half_recall_by_donor': {}}
    for k in np.unique(donors):
        s = donors == k
        yk, pk = y[s].astype(bool), p[s]
        out['AP_by_donor'][str(k)] = float(average_precision_score(yk, pk))
        if near is not None:
            keep = ~near[s]
            out['AP_boundary_dropped_by_donor'][str(k)] = float(average_precision_score(yk[keep], pk[keep]))
        out['false_positive_rate_at_half_recall_by_donor'][str(k)] = float(np.mean(pk[~yk] >= np.median(pk[yk])))
    out['AP'] = float(np.mean(list(out['AP_by_donor'].values())))
    if near is not None:
        out['AP_boundary_dropped'] = float(np.mean(list(out['AP_boundary_dropped_by_donor'].values())))
    fpr = np.array(list(out['false_positive_rate_at_half_recall_by_donor'].values()))
    out['precision_at_half_recall'] = {str(q): float(np.mean(q * .5 / (q * .5 + (1 - q) * fpr))) for q in PREVALENCES}
    return out


def main(mode, target, f, r):
    started = time.monotonic()
    m = meta()
    donors = m['donor']
    ix, genes, xg, symbols = fold(f)
    if mode == 'published':
        src = fw.HERE / f'stage2/codepath/fold{f}'
        is_target, is_control, near = m['celltype.l2'] == 'gdT', m['celltype.l2'] == 'MAIT', None
        panel, sets, spectra = ['TRGV9', 'TRDV2', 'TRDC'], None, None
    else:
        src = fw.HERE / f'stage2/fits/{fw.unit_name(target, f, r)}'
        sets, lab = fw.load_unit(target, f, r)
        other = [t for t in fw.TARGETS if t != target][0]
        is_target, is_control, near = lab[target], lab[other], lab['near_' + target]
        panel = fw.PANELS[target]
        spectra = json.loads((fw.HERE / f'stage2/spectra/{fw.unit_name(target, f, r)}.json').read_text())
    assert (src / 'FIT_DONE.json').exists(), 'fits are not complete'
    dest = src / 'eval'
    dest.mkdir(exist_ok=False)
    files = [Path(__file__), fw.HERE / 'scripts/fw.py', fw.HERE / 'SPEC.md', DATA / 'log_tcells.npz', DATA / 'metadata.npz', RAR / f'fold{f}/split.npz'] + sorted(src.glob('models_*.npz'))
    hashes = {str(p): fw.sha(p) for p in files}
    fw.write_json(dest / 'BEFORE_EVALUATION.json', {'utc': datetime.now(timezone.utc).isoformat(), 'mode': mode, 'target': target, 'fold': f, 'draw': r, 'source_hashes': hashes})
    mk = marker_index(symbols, panel)
    d = {k: donors[v] for k, v in ix.items()}
    for a, b in [('training', 'validation'), ('training', 'test'), ('validation', 'test')]:
        assert not set(ix[a]) & set(ix[b]) and not set(d[a]) & set(d[b])
    xs = {k: xg[v].tocsc() for k, v in ix.items()}
    y = {k: xs[k][:, mk].toarray().astype(float) for k in ix}
    labs = {'target': {k: is_target[v].astype(int) for k, v in ix.items()}, 'control': {k: is_control[v].astype(int) for k, v in ix.items()}}
    t = {k: labs['target'][k].astype(bool) for k in ix}
    tt, test = t['training'], ix['test']
    tgt_test = test[is_target[test]]
    oth_test = np.random.default_rng(5000 + f).permutation(test[~is_target[test]])[:2000]
    c = {'ix': ix, 'mk': mk, 'd': d, 'y': y, 'lab': labs, 'xs': xs, 'panel': panel, 'ref_all': y['training'][tt].mean(0),
         'ref_det': np.array([y['training'][tt][:, j][y['training'][tt][:, j] > 0].mean() for j in range(3)]),
         'dense_target': xg[tgt_test].toarray().astype(np.float64), 'donor_target': donors[tgt_test],
         'dense_other': xg[oth_test].toarray().astype(np.float64), 'donor_other': donors[oth_test]}
    near_test = None if near is None else near[test]
    reference = dmse(y['test'], np.broadcast_to(c['ref_all'], y['test'].shape), d['test'], t['test'])
    order = np.argsort(ix['training'])
    pos = lambda rows: order[np.searchsorted(ix['training'][order], rows)]          # rows of the cell table -> rows of the training codes
    records, probabilities = [], {}
    for path in sorted(src.glob('models_*.npz')):
        name = path.stem[len('models_'):]
        mod = np.load(path)
        base, nogate, control = name.replace('_nogate', ''), name.endswith('_nogate'), name == 'K1'
        idx = np.array([fw._ci()[x] for x in mod['cell_id']])
        group = mod['weighted_group']                                               # target cells of the sample (the random cells for K1)
        wts = mod['weights'].astype(np.float64)
        keep = mod['gene_keep'] if nogate else None
        xk = xs if keep is None else {k: v[:, keep] for k, v in xs.items()}
        comp, mu = mod['components'].astype(np.float64), mod['mean'].astype(np.float64)
        dims = sorted(int(k[2:]) for k in mod.files if k.startswith('W_'))
        n1, n = int(group.sum()), len(idx)
        info = {'mode': mode, 'target': target, 'fold': f, 'draw': r, 'condition': name, 'cells': n, 'group_cells': n1, 'population_share': n1 / n,
                'loss_share': float(wts[group].sum() / wts.sum()), 'weighted': bool(wts.max() > wts.min() + 1e-12), 'epochs': int(mod['epochs']),
                'pca_residual': float(mod['pca_residual']), 'constant_reference_marker_mse': reference}
        if spectra is not None:
            tkey, okey, _ = fw.CONDITIONS['A' if control else base]
            ev_u = np.array(spectra['samples'][f'{tkey}+{okey}']['eigenvalues'])
            info['tau2'] = spectra['tau2']['fake140' if control else tkey]
        fit_pos, a_t = pos(idx), fw.pooling_weight(n1, n - n1)
        if sets is not None:
            un_t = pos(sets['unseen_fake140'] if control else sets['unseen_t'])
            un_o = pos(np.setdiff1d(sets['unseen_o'], sets['unseen_fake140']) if control else sets['unseen_o'])
            dense = {'fitted_target': idx[group], 'unseen_fitting_donor_target': sets['unseen_t'], 'test_target': tgt_test}
        reps = [('pca', dd, comp[:dd], mu - comp[:dd].T @ (comp[:dd] @ mu), False) for dd in ([50] if comp.shape[0] == 50 else list(fw.DIMS))]
        reps += [('relu', dd, mod[f'W_{dd}'].astype(np.float64), mod[f'b_{dd}'].astype(np.float64), True) for dd in dims]
        if 'W400_50' in mod.files:
            reps += [('relu_400', 50, mod['W400_50'].astype(np.float64), mod['b400_50'].astype(np.float64), True)]
        for rep, dd, w, b, relu in reps:
            t0 = time.monotonic()
            rec = {**info, 'representation': rep, 'd': dd}
            z = {k: np.asarray(xk[k] @ w.T) for k in ix}
            if spectra is not None:
                rec['eigenvalue_unweighted_d_plus_1'] = float(ev_u[dd])
                rec['index'] = fw.index(info['loss_share'], n1, info['tau2'], ev_u, dd)
            # identification: the existing logistic readout
            if dd == 50 and not nogate:
                full, probs = evaluate(w, b, relu, c)                               # the complete Step 2 evaluation, unchanged
                rec['step2_evaluation'] = full
                p = probs['target']
            else:
                _, p = classify(z, labs['target'], d['validation'], d['test'])
            rec.update(identification(p, labs['target']['test'], d['test'], near_test))
            probabilities[f'{name}_{rep}_{dd}'] = p.astype(np.float32)
            # encoder against decoder: the model's own decoder and the joint three-marker ridge readout (Step 3 definition)
            if not nogate:
                zs, yt, ym, ys = arrays(z, y)
                coef, sel = fit_ridge(zs, yt, y['validation'], d['validation'], t['validation'], ym, ys)
                pred = (zs['test'] @ coef) * ys + ym
                orig = z['test'] @ w[:, mk] + b[mk]
                if relu:
                    orig = np.maximum(orig, 0)
                rec['primary'] = {'decoder_marker_mse': dmse(y['test'], orig, d['test'], t['test']), 'ridge_marker_mse': dmse(y['test'], pred, d['test'], t['test']),
                                  'ridge_clipped_marker_mse': dmse(y['test'], np.maximum(pred, 0), d['test'], t['test']), 'ridge_selection': sel,
                                  'by_donor': {str(k): {'decoder_marker_mse': float(np.mean((orig[(d['test'] == k) & t['test']] - y['test'][(d['test'] == k) & t['test']]) ** 2)),
                                                        'ridge_marker_mse': float(np.mean((pred[(d['test'] == k) & t['test']] - y['test'][(d['test'] == k) & t['test']]) ** 2)),
                                                        'n': int(np.sum((d['test'] == k) & t['test']))} for k in np.unique(d['test'])}}
                if 'step2_evaluation' in rec:
                    assert abs(rec['primary']['decoder_marker_mse'] - np.mean([rec['step2_evaluation']['markers'][g]['original_decoder']['mse'] for g in panel])) < 1e-8
            # separation of fitted cells, unseen cells of the same donors, and validation donors; the gap ratio G
            if sets is not None:
                zt = z['training']
                fit = fw.separation(zt[fit_pos[group]], zt[fit_pos[~group]], a_t)
                uns = fw.separation(zt[un_t], zt[un_o], a_t)
                rec['separation'] = {'fitted': fit, 'unseen': uns}
                rec['G'] = fw.gap_ratio(fit, uns)
                if not control:
                    vld = fw.separation(z['validation'][t['validation']], z['validation'][~t['validation']], a_t)
                    rec['separation']['validation'] = vld
                    rec['G_validation'] = fw.gap_ratio(fit, vld)
                if rep == 'pca':
                    lev = fw.weighted_leverage(zt[fit_pos] - comp[:dd] @ mu, wts, mod['eigenvalues'].astype(np.float64), dd)
                    rec['leverage_group'], rec['leverage_expected'] = float(lev[group].sum()), info['loss_share'] * dd
                    rec['eigenvalue_weighted_d'], rec['eigenvalue_weighted_d_plus_1'] = float(mod['eigenvalues'][dd - 1]), float(mod['eigenvalues'][dd])
                if not nogate and not control:
                    gap = {}
                    for g, rows in dense.items():
                        xd = xg[rows].toarray().astype(np.float64)
                        pr = (xd @ w.T) @ w + b
                        if relu:
                            pr = np.maximum(pr, 0)
                        gap[g] = {'n': int(len(rows)), 'marker_mse': donor_mean(((pr[:, mk] - xd[:, mk]) ** 2).mean(1), donors[rows]),
                                  'cell_mse_all_genes': donor_mean(((pr - xd) ** 2).mean(1), donors[rows])}
                    rec['decoder_error_by_cell_group'] = gap
            rec['seconds'] = time.monotonic() - t0
            records.append(rec)
            print('EVAL', mode, target, f, r, '%-13s %-8s d=%-3d AP %.3f | G %s | decoder %s ridge %s | %.0fs' % (
                name, rep, dd, rec['AP'], '%.2f' % rec['G'] if rec.get('G') else 'n/a',
                '%.2f' % rec['primary']['decoder_marker_mse'] if 'primary' in rec else 'n/a', '%.2f' % rec['primary']['ridge_marker_mse'] if 'primary' in rec else 'n/a', rec['seconds']), flush=True)
        fw.write_json(dest / 'RESULTS.json', records)
    np.savez_compressed(dest / 'probabilities.npz', test_ids=m['cell_id'][test], test_donors=d['test'], test_target=labs['target']['test'], **probabilities)
    if mode == 'published':
        codepath_check(records, f)
    assert all(fw.sha(p) == h for p, h in hashes.items())
    import sklearn
    fw.write_json(dest / 'EVAL_DONE.json', {'status': 'complete', 'records': len(records), 'seconds': time.monotonic() - started, 'unchanged_inputs': hashes,
                                            'evaluation_prevalence': {k: float(labs['target'][k].mean()) for k in ix}, 'donors': {k: np.unique(v).tolist() for k, v in d.items()},
                                            'numpy': np.__version__, 'sklearn': sklearn.__version__})
    print('EVAL_DONE', mode, target, f, r, round(time.monotonic() - started), flush=True)


def codepath_check(records, f):
    """SPEC.md section 9, rule 2: the new scripts must reproduce the saved Step 2 values of conditions A and AW, draw 0."""
    old = json.loads((fw.EXT / f'step2_rarity/output/gdT/fold{f}_draw0/RESULTS.json').read_text())
    old = {(q['condition'], q['representation']): q for q in old}
    worst, rows = 0., []
    for rec in records:
        o = old[(rec['condition'], 'pca' if rec['representation'] == 'pca' else 'relu_matched_presentations')]
        new = rec['step2_evaluation']
        pairs = [('AP', new['target']['AP'], o['target']['AP']), ('AP markers removed', new['target_markers_removed']['AP'], o['target_markers_removed']['AP']),
                 ('AP control', new['control_population']['AP'], o['control_population']['AP']),
                 ('whole-cell error target', new['whole_cell_mse']['test_target'], o['whole_cell_mse']['test_target'])]
        for g in new['markers']:
            pairs += [(g + ' decoder mse', new['markers'][g]['original_decoder']['mse'], o['markers'][g]['original_decoder']['mse']),
                      (g + ' ridge mse', new['markers'][g]['ridge_intact']['mse'], o['markers'][g]['ridge_intact']['mse'])]
        for label, a, b in pairs:
            rel = abs(a - b) / max(abs(b), 1e-12)
            worst = max(worst, rel)
            rows.append({'condition': rec['condition'], 'representation': rec['representation'], 'quantity': label, 'new': a, 'step2': b, 'relative_difference': rel})
    fw.write_json(fw.HERE / f'stage2/codepath/CODEPATH_CHECK_fold{f}.json', {'largest_relative_difference': worst, 'passed': bool(worst < 1e-6), 'rows': rows})
    print('CODEPATH fold %d: largest relative difference %.2e over %d quantities -> %s' % (f, worst, len(rows), 'PASSED' if worst < 1e-6 else 'FAILED'), flush=True)
    assert worst < 1e-6


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
