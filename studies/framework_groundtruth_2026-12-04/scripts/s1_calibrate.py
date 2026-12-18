"""Stage 1 (SPEC.md section 5). Calibration on the saved Step 2 fits, published labels. No fitting, no GPU.

For every saved unit and condition: the memorisation index, the separation of fitted cells, of unseen cells of the
same donors and of validation donors, and the gap ratio G. PCA at d = 5, 10, 25, 50 (leading components of the saved
fit) and the saved ReLU model at d = 50. Test donors are not read.
Usage: s1_calibrate.py            writes stage1/CALIBRATION.json and prints a summary
"""
import json
import time

import numpy as np

import fw
from common import meta, fold, _cache

OUT = fw.EXT / 'step2_rarity/output'
DEST = fw.HERE / 'stage1'
CONDS = ['C', 'A', 'B', 'E', 'CW', 'AW']
DIMS = [5, 10, 25, 50]


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    m = meta()
    labels = m['celltype.l2']
    rows, t0 = [], time.time()
    for f in range(4):
        ix, genes, xg, symbols = fold(f)
        tr, val = ix['training'], ix['validation']
        for target in ['gdT', 'MAIT']:
            vt, vo = val[labels[val] == target], val[labels[val] != target]
            xvt, xvo = xg[vt], xg[vo]
            for r in range(3):
                dest = OUT / target / f'fold{f}_draw{r}'
                samp = np.load(dest / 'samples.npz')
                idxs = {c: np.array([_cache['ci'][x] for x in samp[c]]) for c in CONDS}
                used = np.unique(np.concatenate(list(idxs.values())))
                free = np.setdiff1d(tr, used)
                rng = np.random.default_rng(900 + 10 * f + r)
                un_t = free[labels[free] == target]
                un_o = rng.permutation(free[labels[free] != target])[:20000]
                xut, xuo = xg[un_t], xg[un_o]
                mods = {c: np.load(dest / f'models_{c}.npz') for c in CONDS}
                for c in CONDS:
                    mod = mods[c]
                    idx = idxs[c]
                    is_t = labels[idx] == target
                    w = mod['weights'].astype(np.float64)
                    n1, n = int(is_t.sum()), len(idx)
                    share = float(w[is_t].sum() / w.sum())
                    xi = xg[idx]
                    tau2 = fw.target_spread(xi[is_t])
                    ev_unweighted = mods[c.rstrip('W')]['eigenvalues'].astype(np.float64)   # same cells, uniform loss
                    ev = mod['eigenvalues'].astype(np.float64)
                    comp, mu = mod['components'].astype(np.float64), mod['mean'].astype(np.float64)
                    codes = {'pca': comp, 'relu': mod['W'].astype(np.float64)}
                    z = {rep: {'fit': np.asarray(xi @ v.T), 'ut': np.asarray(xut @ v.T), 'uo': np.asarray(xuo @ v.T),
                               'vt': np.asarray(xvt @ v.T), 'vo': np.asarray(xvo @ v.T)} for rep, v in codes.items()}
                    zc = z['pca']['fit'] - comp @ mu
                    for rep in codes:
                        for d in (DIMS if rep == 'pca' else [50]):
                            q = z[rep]
                            a_t = fw.pooling_weight(n1, n - n1)
                            fit = fw.separation(q['fit'][is_t, :d], q['fit'][~is_t, :d], a_t)
                            uns = fw.separation(q['ut'][:, :d], q['uo'][:, :d], a_t)
                            vld = fw.separation(q['vt'][:, :d], q['vo'][:, :d], a_t)
                            by_size = {'unseen': fw.separation(q['ut'][:, :d], q['uo'][:, :d]), 'validation': fw.separation(q['vt'][:, :d], q['vo'][:, :d])}
                            mi = fw.index(share, n1, tau2, ev_unweighted, d)
                            row = dict(target=target, fold=f, draw=r, condition=c, representation=rep, d=d, n_target=n1, cells=n,
                                       loss_share=share, weighted=bool(c.endswith('W')), tau2=tau2, eigenvalue_d_plus_1_unweighted=float(ev_unweighted[d]),
                                       index=mi, band=fw.band(mi), fitted=fit, unseen=uns, validation=vld,
                                       G=fw.gap_ratio(fit, uns), G_validation=fw.gap_ratio(fit, vld),
                                       G_pooled_by_size=fw.gap_ratio(fit, by_size['unseen']), G_validation_pooled_by_size=fw.gap_ratio(fit, by_size['validation']))
                            if rep == 'pca':
                                row['leverage_target'] = float(fw.weighted_leverage(zc, w, ev, d)[is_t].sum())
                                row['leverage_expected'] = share * d
                            rows.append(row)
        print('fold', f, 'done', round(time.time() - t0), 's', flush=True)
    base = {(r['target'], r['fold'], r['draw'], r['representation'], r['d']): r for r in rows if r['condition'] == 'A'}
    for r in rows:
        b = base[(r['target'], r['fold'], r['draw'], r['representation'], r['d'])]
        r['G_relative'] = r['G'] / b['G']
        r['G_validation_relative'] = r['G_validation'] / b['G_validation']
    fw.write_json(DEST / 'CALIBRATION.json', rows)
    summarize(rows)
    print('\n===== natural-frequency condition A, PCA: G per fold (mean of 3 draws), fixed pooling weight | pooled by size || against validation donors, same two')
    for target in ['gdT', 'MAIT']:
        for d in DIMS:
            q = lambda f, k: np.mean([r[k] for r in rows if r['target'] == target and r['condition'] == 'A' and r['representation'] == 'pca' and r['d'] == d and r['fold'] == f])
            print('  %-4s d=%-2d  %s | %s || %s | %s' % (target, d, *[' '.join('%.2f' % q(f, k) for f in range(4)) for k in ('G', 'G_pooled_by_size', 'G_validation', 'G_validation_pooled_by_size')]))
    print('\n===== weighted conditions, PCA d=50 and ReLU: G | G relative to A | G(validation) relative to A, per fold')
    for rep in ['pca', 'relu']:
        for target in ['gdT', 'MAIT']:
            for c in ['AW', 'CW']:
                q = lambda f, k: np.mean([r[k] for r in rows if r['target'] == target and r['condition'] == c and r['representation'] == rep and r['d'] == 50 and r['fold'] == f])
                print('  %-4s %-4s %-2s  %s | %s | %s' % (rep, target, c, *[' '.join('%.2f' % q(f, k) for f in range(4)) for k in ('G', 'G_relative', 'G_validation_relative')]))


def summarize(rows):
    g = lambda q, k: float(np.mean([r[k] for r in q]))
    print('\nBands: safe m <= %.2f, unsafe m >= %.2f; memorised when G > %.2f' % (fw.M_SAFE, fw.M_UNSAFE, fw.GAP_THRESHOLD))
    for target in ['gdT', 'MAIT']:
        for rep, dims in [('pca', DIMS), ('relu', [50])]:
            print('\n=====', target, rep, '| means over 12 units; [n of 12 units with G > %.2f]' % fw.GAP_THRESHOLD)
            print('cond  d   index  band     | separation fitted / unseen / validation (corrected) |   G    G(val) | leverage (expected)')
            for c in CONDS:
                for d in dims:
                    q = [r for r in rows if r['target'] == target and r['representation'] == rep and r['condition'] == c and r['d'] == d]
                    mem = sum(r['G'] is not None and r['G'] > fw.GAP_THRESHOLD for r in q)
                    lev = ('%5.1f (%.2f)' % (g(q, 'leverage_target'), g(q, 'leverage_expected'))) if rep == 'pca' else ''
                    print('%-3s %3d  %5.2f  %-8s |  %5.2f / %5.2f / %5.2f  | %5.2f  %5.2f [%2d] | %s' % (
                        c, d, g(q, 'index'), fw.band(g(q, 'index')), np.mean([r['fitted']['corrected'] for r in q]), np.mean([r['unseen']['corrected'] for r in q]),
                        np.mean([r['validation']['corrected'] for r in q]), g(q, 'G'), g(q, 'G_validation'), mem, lev))
    print('\n===== F3 on the saved fits (PCA): units with G(d=5) < G(d=50) and G(d=10) < G(d=50)')
    for target in ['gdT', 'MAIT']:
        for c in ['AW', 'CW']:
            ok = 0
            for f in range(4):
                for r in range(3):
                    v = {x['d']: x['G'] for x in rows if x['target'] == target and x['fold'] == f and x['draw'] == r and x['condition'] == c and x['representation'] == 'pca'}
                    ok += v[5] < v[50] and v[10] < v[50]
            print('  %s %s: %d of 12' % (target, c, ok))
    print('\n===== F4 on the saved fits: weighted conditions in the safe or unsafe band, correct when safe with G <= threshold or unsafe with G > threshold')
    for rep in ['pca', 'relu']:
        for target in ['gdT', 'MAIT']:
            q = [r for r in rows if r['target'] == target and r['representation'] == rep and r['weighted'] and r['band'] != 'between']
            for b in ['safe', 'unsafe']:
                s = [r for r in q if r['band'] == b]
                right = sum((r['G'] <= fw.GAP_THRESHOLD) == (b == 'safe') for r in s)
                print('  %s %s %s band: %d of %d correct' % (rep, target, b, right, len(s)))
    print('\n===== every fit ordered by index (both populations): index range -> G minimum / median / maximum, share with G > threshold')
    for rep in ['pca', 'relu']:
        q = sorted([r for r in rows if r['representation'] == rep], key=lambda r: r['index'])
        edges = [0, .05, .1, .15, .2, .3, .4, .5, .6, .75, .9, 1.05, 1.2, 1.6, 2.2, 9]
        for lo, hi in zip(edges[:-1], edges[1:]):
            s = [r for r in q if lo <= r['index'] < hi]
            if s:
                gs = np.array([r['G'] for r in s])
                print('  %s index %.2f to %.2f: n %3d | G %.2f / %.2f / %.2f | memorised %3.0f%% | weighted %3.0f%% | d %s' % (
                    rep, lo, hi, len(s), gs.min(), np.median(gs), gs.max(), 100 * np.mean(gs > fw.GAP_THRESHOLD), 100 * np.mean([r['weighted'] for r in s]), sorted({r['d'] for r in s})))


if __name__ == '__main__':
    main()
