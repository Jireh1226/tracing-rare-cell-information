"""EXPLORATORY, written on 5 December 2026 after every verdict of SPEC.md was known. It decides no claim.

Question: does the separation of a rare population in the code give its identification error at a given frequency?

Link under test (no free parameter). If target and other cells are Gaussian in the code with a common covariance and
Mahalanobis separation D, a linear readout at recall R has false-positive rate FPR(R) = Phi(Phi^-1(R) - D). At R = 0.5
this is Phi(-D). Part A of the framework then gives precision at prevalence q: 0.5 q / (0.5 q + (1 - q) Phi(-D)).
Together: frequency (q), compression (D depends on the code and its dimension) and error (1 - precision).

What is compared, per unit, condition, dimension and model, from the stored result files only (no fit, no test cell is
read again):
  D_fit   bias-corrected separation of the fitted cells. Known from the training sample alone.
  D_held  the same for held-out cells: validation donors (blood), unseen cells of the fitted batches (marrow, the only
          held-out separation stored), test sections (kidney).
  D_imp   the separation that the measured false-positive rate implies: -Phi^-1(FPR at half recall), mean over the
          test donors, sites or sections. A donor with FPR of zero has no finite value and is counted separately.
  precision at prevalences of 0.5% and 5%: predicted from D_fit and from D_held, against the stored measured value.

Written down before the script was run on all records (one record, Vd2 fold 0 draw 0, PCA, d = 50, natural frequency,
had been looked at):
  (a) If the Gaussian link holds, D_held - D_imp is near zero at natural frequency (within about 0.3).
  (b) For weighted fits whose index is in the unsafe band, D_fit exceeds D_imp by more than it does at natural frequency.
  (c) Across the conditions of one unit, D_held and D_imp are ordered alike (rank correlation high and positive).
Whatever comes out is reported. No constant is fitted to make the link agree.
Run from the project folder: python checks/explore_error_prediction.py
"""
import glob
import json

import numpy as np
from scipy.stats import norm, spearmanr

SAFE, UNSAFE = 0.4, 0.9
STAGES = [('blood Vd2', 'stage2/fits/Vd2_fold*_draw*/eval/RESULTS.json', 'validation'),
          ('blood MAIT', 'stage2/fits/MAIT_fold*_draw*/eval/RESULTS.json', 'validation'),
          ('marrow cDC2', 'stage3/fits/site*_draw*/eval/RESULTS.json', 'unseen'),
          ('kidney sections', 'stage4/fits/fold*_draw*/eval/RESULTS.json', 'test')]


def precision(q, d):
    return 0.5 * q / (0.5 * q + (1 - q) * norm.cdf(-d))


def group(q):
    if not q['weighted']:
        return 'not weighted'
    return 'weighted, safe' if q['index'] <= SAFE else 'weighted, unsafe' if q['index'] >= UNSAFE else 'weighted, between'


def load(pattern, held):
    rows = []
    for f in sorted(glob.glob(pattern)):
        for q in json.load(open(f)):
            if q['representation'] not in ('pca', 'relu') or q['condition'] == 'K1' or q['condition'].endswith('_nogate'):
                continue
            fpr = np.array(list(q['false_positive_rate_at_half_recall_by_donor'].values()), float)
            ok = fpr > 0
            rows.append({'unit': (q['fold'], q['draw']), 'rep': q['representation'], 'cond': q['condition'], 'd': q['d'], 'group': group(q),
                         'D_fit': q['separation']['fitted']['corrected'], 'D_held': q['separation'][held]['corrected'],
                         'D_imp': float(np.mean(-norm.ppf(fpr[ok]))) if ok.any() else np.nan, 'zero_fpr': int((~ok).sum()), 'donors': len(fpr),
                         'P005': q['precision_at_half_recall']['0.005'], 'P05': q['precision_at_half_recall']['0.05']})
    return rows


def describe(rows):
    a = lambda k: np.array([r[k] for r in rows], float)
    ok = np.isfinite(a('D_imp'))
    out = 'n %4d | D_fit %.2f  D_held %.2f  D_imp %.2f | D_held - D_imp %+.2f (within 0.3 in %3.0f%%) | D_fit - D_imp %+.2f' % (
        len(rows), a('D_fit').mean(), a('D_held').mean(), a('D_imp')[ok].mean(), (a('D_held') - a('D_imp'))[ok].mean(),
        100 * np.mean(np.abs((a('D_held') - a('D_imp'))[ok]) <= 0.3), (a('D_fit') - a('D_imp'))[ok].mean())
    out += ' | precision at 0.5%%: measured %.3f, from D_held %.3f, from D_fit %.3f, mean absolute difference %.3f and %.3f' % (
        a('P005').mean(), precision(.005, a('D_held')).mean(), precision(.005, a('D_fit')).mean(),
        np.abs(precision(.005, a('D_held')) - a('P005')).mean(), np.abs(precision(.005, a('D_fit')) - a('P005')).mean())
    out += ' | at 5%%: measured %.3f, from D_held %.3f, from D_fit %.3f' % (a('P05').mean(), precision(.05, a('D_held')).mean(), precision(.05, a('D_fit')).mean())
    return out


def rank(rows, key):
    rho = []
    for u in sorted({r['unit'] for r in rows}):
        q = [r for r in rows if r['unit'] == u and np.isfinite(r['D_imp'])]
        if len(q) >= 5:
            rho.append(spearmanr([r[key] for r in q], [r['D_imp'] for r in q])[0])
    return (np.mean(rho), np.min(rho), len(rho)) if rho else (np.nan, np.nan, 0)


for name, pattern, held in STAGES:
    allrows = load(pattern, held)
    print('\n== %s | held-out separation: %s | %d records, %d test donors (or sites, sections) with FPR of zero out of %d ==' % (
        name, held, len(allrows), sum(r['zero_fpr'] for r in allrows), sum(r['donors'] for r in allrows)))
    for rep in ('pca', 'relu'):
        rows = [r for r in allrows if r['rep'] == rep]
        print(' %s' % rep)
        for g in ('not weighted', 'weighted, safe', 'weighted, between', 'weighted, unsafe'):
            q = [r for r in rows if r['group'] == g]
            if q:
                print('   %-18s %s' % (g, describe(q)))
        for key in ('D_held', 'D_fit'):
            m, lo, n = rank(rows, key)
            print('   rank correlation of %s with D_imp across the conditions of a unit: mean %.2f, lowest %.2f, %d units' % (key, m, lo, n))
        nat = sorted({r['d'] for r in rows if r['cond'] in ('A', 'N')})
        print('   natural frequency by dimension (condition A, N): d | D_fit | D_held | D_imp | precision at 0.5%%: from D_fit, from D_held, measured')
        for d in nat:
            q = [r for r in rows if r['cond'] in ('A', 'N') and r['d'] == d]
            a = lambda k: np.array([r[k] for r in q], float)
            print('     d=%-3d | %.2f | %.2f | %.2f | %.3f, %.3f, %.3f' % (d, a('D_fit').mean(), a('D_held').mean(), np.nanmean(a('D_imp')),
                                                                         precision(.005, a('D_fit')).mean(), precision(.005, a('D_held')).mean(), a('P005').mean()))
