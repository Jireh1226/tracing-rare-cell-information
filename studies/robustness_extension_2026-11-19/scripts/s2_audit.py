"""Step 2 audit. Cells by type and donor, target support, marker detection and target distinctiveness.

No model is fitted. Expression statistics use fitting-donor cells of each fold only (the pool the encoders sample from).
Labels and donor counts are tabulated for all cells because the folds rotate every donor through fitting.
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4'
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/work/rare-cell-study')
REVIEW = ROOT / 'claude_review_20261118'
HERE = ROOT / 'robustness_extension_2026-11-19'
sys.path.insert(0, str(REVIEW / 'scripts'))
from common import meta, fold, marker_index, GDT, MAIT, DATA, _cache  # noqa: E402

PANELS = {'gdT': GDT, 'MAIT': MAIT}


def moments(x):
    """Mean vector, per-gene variance and total variance (trace) of a sparse block of cells."""
    n = x.shape[0]
    mu = np.asarray(x.mean(0)).ravel()
    sq = np.asarray(x.multiply(x).mean(0)).ravel()
    var = np.maximum(sq - mu ** 2, 0)
    return n, mu, var, float(var.sum())


def main():
    m = meta()
    labels, donors = m['celltype.l2'].astype(str), m['donor'].astype(str)
    types, dn = np.unique(labels), np.unique(donors)
    out = {'cells': int(len(labels)), 'donors': dn.tolist(),
           'cells_by_type_and_donor': {t: {d: int(np.sum((labels == t) & (donors == d))) for d in dn} for t in types},
           'cells_by_donor': {d: int(np.sum(donors == d)) for d in dn}, 'folds': []}
    for f in range(4):
        ix, genes, x, symbols = fold(f)
        sp = np.load(DATA / f'readouts_fold{f}/split_seed0.npz')
        rep = np.array([_cache['ci'][c] for c in sp['representation_cells']])
        clf = np.array([_cache['ci'][c] for c in sp['classifier_cells']])
        assert set(rep) <= set(ix['training']) and not set(rep) & set(clf)
        rec = {'fold': f, 'genes': int(len(genes)), 'donors': {k: np.unique(donors[v]).tolist() for k, v in ix.items()},
               'cells': {k: int(len(v)) for k, v in ix.items()}, 'representation_pool_cells': int(len(rep)),
               'classifier_cells_excluded_from_pool': int(len(clf)), 'pool_cells_by_type': {t: int(np.sum(labels[rep] == t)) for t in types},
               'targets': {}}
        ev = np.load(REVIEW / f'out/pca_large/fold{f}_low.npz')['eigenvalues']
        rec['uniform_28000_cell_pca_eigenvalues'] = {'1': float(ev[0]), '10': float(ev[9]), '50': float(ev[49]), '51': float(ev[50]), '100': float(ev[99])}
        stats = {t: moments(x[rep[labels[rep] == t]]) for t in types if np.sum(labels[rep] == t) >= 100}
        for target, panel in PANELS.items():
            mk = marker_index(symbols, panel)
            tr = rep[labels[rep] == target]
            ot = rep[labels[rep] != target]
            nT, muT, varT, trT = stats[target]
            nR, muR, varR, trR = moments(x[ot])
            delta = muT - muR
            raw = float(delta @ delta)
            corrected = raw - trT / nT - trR / nR                 # removes the sampling-noise inflation of a squared distance
            pooled = np.sqrt((varT + varR) / 2)
            ok = pooled > 1e-8
            dstd = np.zeros_like(delta)
            dstd[ok] = delta[ok] / pooled[ok]
            order = np.argsort(-dstd)
            near = []
            for t, (n2, mu2, var2, tr2) in stats.items():
                if t == target:
                    continue
                dd = muT - mu2
                near.append((float(dd @ dd) - trT / nT - tr2 / n2, t, n2))
            near.sort()
            lam50 = float(ev[49])
            # share p at which the between-group variance p(1-p)*distance^2 equals the 50th eigenvalue of the pool
            disc = 1 - 4 * lam50 / corrected
            det = {}
            for name, cells in [('target', tr), ('other', ot)]:
                v = x[cells][:, mk].toarray()
                det[name] = {g: {'detection_rate': float((v[:, j] > 0).mean()), 'mean_log_expression': float(v[:, j].mean()),
                                 'mean_when_detected': float(v[:, j][v[:, j] > 0].mean()) if (v[:, j] > 0).any() else None} for j, g in enumerate(panel)}
            by_donor = {}
            for d in np.unique(donors[rep]):
                c = tr[donors[tr] == d]
                v = x[c][:, mk].toarray()
                by_donor[d] = {'pool_target_cells': int(len(c)), 'pool_other_cells': int(np.sum(donors[ot] == d)),
                               'detection_rate': {g: float((v[:, j] > 0).mean()) for j, g in enumerate(panel)}}
            rec['targets'][target] = {
                'pool_target_cells': int(len(tr)), 'pool_other_cells': int(len(ot)), 'natural_pool_share': float(len(tr) / len(rep)),
                'largest_N_at_0.5_percent': int(min(len(ot) / .995, len(tr) / .005)), 'by_fitting_donor': by_donor,
                'evaluation_target_cells': {k: {d: int(np.sum((labels[ix[k]] == target) & (donors[ix[k]] == d))) for d in np.unique(donors[ix[k]])} for k in ['validation', 'test']},
                'evaluation_prevalence': {k: float(np.mean(labels[ix[k]] == target)) for k in ['validation', 'test']},
                'marker_detection': det,
                'distinctiveness': {
                    'squared_centroid_distance_to_other_cells': corrected, 'uncorrected': raw,
                    'target_total_variance': trT, 'other_total_variance': trR, 'distance_over_within_target_sd': float(np.sqrt(max(corrected, 0) / trT)),
                    'genes_standardized_difference_above_1': int((dstd > 1).sum()), 'genes_standardized_difference_above_0.5': int((dstd > .5).sum()),
                    'genes_standardized_difference_below_minus_0.5': int((dstd < -.5).sum()),
                    'top_genes': [{'symbol': str(symbols[j]), 'standardized_difference': float(dstd[j]), 'mean_difference': float(delta[j])} for j in order[:12]],
                    'marker_standardized_difference': {g: float(dstd[j]) for g, j in zip(panel, mk)},
                    'marker_share_of_squared_distance': {g: float(delta[j] ** 2 / raw) for g, j in zip(panel, mk)},
                    'nearest_types': [{'type': t, 'squared_centroid_distance': v, 'pool_cells': n2} for v, t, n2 in near[:4]],
                    'between_group_variance_at_0.5_percent': .005 * .995 * corrected, 'between_group_variance_at_5_percent': .05 * .95 * corrected,
                    'share_where_between_group_variance_equals_eigenvalue_50': float((1 - np.sqrt(disc)) / 2) if disc > 0 else None}}
            dd = rec['targets'][target]['distinctiveness']
            print('fold', f, target, 'pool', len(tr), 'of', len(rep), '| per donor', {d: v['pool_target_cells'] for d, v in by_donor.items()},
                  '| dist2 %.2f (sd units %.2f) nearest %s %.2f | genes d>1: %d, >0.5: %d | between-var at 0.5%%: %.3f at 5%%: %.3f vs ev50 %.3f ev51 %.3f | p* %s' % (
                      corrected, dd['distance_over_within_target_sd'], near[0][1], near[0][0], dd['genes_standardized_difference_above_1'],
                      dd['genes_standardized_difference_above_0.5'], dd['between_group_variance_at_0.5_percent'], dd['between_group_variance_at_5_percent'],
                      lam50, float(ev[50]), dd['share_where_between_group_variance_equals_eigenvalue_50']), flush=True)
            print('     detection in target:', {g: round(v['detection_rate'], 3) for g, v in det['target'].items()}, 'in other:', {g: round(v['detection_rate'], 3) for g, v in det['other'].items()},
                  '| marker share of distance2:', {g: round(v, 3) for g, v in dd['marker_share_of_squared_distance'].items()}, flush=True)
        out['folds'].append(rec)
    (HERE / 'step2_rarity/AUDIT_CELLS.json').write_text(json.dumps(out, indent=1) + '\n')
    print('types:', {t: int(np.sum(labels == t)) for t in types})
    print('gdT by donor:', out['cells_by_type_and_donor']['gdT'], 'MAIT by donor:', out['cells_by_type_and_donor']['MAIT'])
    print('S2_AUDIT_DONE')


if __name__ == '__main__':
    main()
