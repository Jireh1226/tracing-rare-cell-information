# Read-only exploratory pilot on SAVED Step 2 PCA fits. No fitting of representations, nothing written. Prints only.
import sys, json, time, numpy as np
from pathlib import Path
ROOT = Path('/work/rare-cell-study')
sys.path.insert(0, str(ROOT / 'claude_review_20261118/scripts'))
from common import meta, fold, _cache
from scipy.stats import spearmanr, norm
OUT = ROOT / 'robustness_extension_2026-11-19/step2_rarity/output'
m = meta(); labels, donors = m['celltype.l2'], m['donor']
CONDS = ['C', 'A', 'B', 'E', 'CW', 'AW']
rows = []; t0 = time.time()
def mean(x): return np.asarray(x.mean(0)).ravel()
def totvar(x, mu): return float(x.multiply(x).sum() / x.shape[0] - mu @ mu)
shown = False
for f in range(4):
    ix, genes, xg, symbols = fold(f)
    G = xg.shape[1]
    val = ix['validation']; xv = xg[val].tocsr()
    for target in ['gdT', 'MAIT']:
        tv = labels[val] == target
        mvt, mvo = mean(xv[tv]), mean(xv[~tv])
        dval = mvt - mvo
        nd2 = dval @ dval - totvar(xv[tv], mvt) / tv.sum() - totvar(xv[~tv], mvo) / (~tv).sum()   # noise-corrected squared distance
        for r in range(3):
            dest = OUT / target / f'fold{f}_draw{r}'
            res = json.load(open(dest / 'RESULTS.json'))
            if not shown:
                print('G', G, 'validation cells', len(val), 'record keys', list(res[0].keys())); print('target keys', list(res[0]['target'].keys()), 'whole', res[0]['whole_cell_mse']); shown = True
            samp = np.load(dest / 'samples.npz')
            base = None
            for c in ['A'] + [k for k in CONDS if k != 'A']:
                mod = np.load(dest / f'models_{c}.npz')
                V = mod['components'].astype(np.float64); ev = mod['eigenvalues'].astype(np.float64); w = mod['weights'].astype(np.float64)
                idx = np.array([_cache['ci'][x] for x in samp[c]])
                is_t = labels[idx] == target
                xi = xg[idx].tocsr(); xt, xo = xi[is_t], xi[~is_t]
                mt, mo = mean(xt), mean(xo); n1, N = int(is_t.sum()), len(idx)
                pi = float(w[is_t].sum() / w.sum())
                tau2 = totvar(xt, mt)
                # captured share of the mean difference, and code-space separation, both on validation donors (not test)
                cv = V @ dval
                rho = float(cv @ cv / (dval @ dval))
                zv = np.asarray(xv @ V.T)
                zt, zo = zv[tv], zv[~tv]
                S = ((zt - zt.mean(0)).T @ (zt - zt.mean(0)) + (zo - zo.mean(0)).T @ (zo - zo.mean(0))) / (len(zv) - 2)
                dz = zt.mean(0) - zo.mean(0)
                dprime = float(np.sqrt(dz @ np.linalg.solve(S, dz)))
                kappa = pi / n1 * tau2 / ev[50]
                rec = {q['representation']: q for q in res if q['condition'] == c}
                p = rec['pca']; rl = rec['relu_matched_presentations']
                row = dict(target=target, fold=f, draw=r, cond=c, pi=pi, n1=n1, N=N, tau2=tau2, ev50=ev[49], ev51=ev[50], rho=rho, dprime=dprime,
                           auc_pred=float(norm.cdf(dprime / np.sqrt(2))), kappa=kappa, lev=p['target_cell_leverage_sum'],
                           naive=p['between_group_variance_at_loss_share'] / ev[49], nd2=nd2,
                           ap_pca=p['target']['AP'], ap_relu=rl['target']['AP'],
                           wc_pca=p['whole_cell_mse']['test_target'], wc_relu=rl['whole_cell_mse']['test_target'])
                if c == 'A':
                    # a-priori rank-one prediction from the natural-frequency fit only: background axes + one residual direction
                    d_in = mt - mo
                    cpar = V @ d_in; dperp = d_in - V.T @ cpar; nperp = np.linalg.norm(dperp); u = dperp / nperp
                    pu = np.asarray(xo @ u).ravel(); lam_perp = float(pu.var())
                    base = dict(V=V, ev=ev, c=np.r_[cpar, nperp], lam=np.r_[ev[:50], lam_perp], pA=pi)
                    row['align'] = float(cpar @ cpar / (d_in @ d_in)); row['lam_perp'] = lam_perp
                preds = {}
                for share in [.005, .05, .2]:
                    s = share * (1 - share) - base['pA'] * (1 - base['pA'])
                    M = np.diag(base['lam']) + s * np.outer(base['c'], base['c'])
                    th, q = np.linalg.eigh(M)
                    inert = base['ev'][50:]
                    cut = np.sort(np.r_[th, inert])[::-1][49]
                    keep = th >= cut
                    preds[share] = float(((q[:, keep].T @ base['c']) ** 2).sum() / (base['c'] @ base['c']))
                row['rho_pred_005'], row['rho_pred_05'], row['rho_pred_20'] = preds[.005], preds[.05], preds[.2]
                rows.append(row)
    print('fold', f, 'done', round(time.time() - t0), 's', flush=True)

import collections
for target in ['gdT', 'MAIT']:
    R = [r for r in rows if r['target'] == target]
    print('\n=====', target, '(12 fits per condition; means)')
    print('cond  loss_share  n1    N   | naive  kappa  leverage | rho(val)  d-prime  AUCpred | AP_pca AP_relu | target cell MSE pca / relu')
    for c in CONDS:
        q = [r for r in R if r['cond'] == c]; g = lambda k: np.mean([r[k] for r in q])
        print('%-4s  %.3f  %4d %6d | %5.2f  %5.2f  %6.1f  | %.3f  %.2f  %.3f | %.3f  %.3f | %.4f / %.4f' % (
            c, g('pi'), g('n1'), g('N'), g('naive'), g('kappa'), g('lev'), g('rho'), g('dprime'), g('auc_pred'), g('ap_pca'), g('ap_relu'), g('wc_pca'), g('wc_relu')))
    a = [r for r in R if r['cond'] == 'A']
    print('natural-frequency fit: share of mean difference already inside the top-50 background axes %.3f | background variance along the remainder %.3f vs 51st eigenvalue %.3f | noise-corrected squared distance %.1f' % (
        np.mean([r['align'] for r in a]), np.mean([r['lam_perp'] for r in a]), np.mean([r['ev51'] for r in a]), np.mean([r['nd2'] for r in a])))
    print('rank-one prediction of captured share at loss share 0.5%% / 5%% / 20%%: %.3f / %.3f / %.3f ; observed rho(val): A %.3f, AW %.3f, E %.3f, B %.3f' % (
        np.mean([r['rho_pred_005'] for r in a]), np.mean([r['rho_pred_05'] for r in a]), np.mean([r['rho_pred_20'] for r in a]),
        *[np.mean([r['rho'] for r in R if r['cond'] == c]) for c in ['A', 'AW', 'E', 'B']]))
    # do the state variables track outcomes? within fold-and-draw ranks across the six conditions
    def within(xk, yk):
        out = []
        for f in range(4):
            for d in range(3):
                q = [r for r in R if r['fold'] == f and r['draw'] == d]
                out.append(spearmanr([r[xk] for r in q], [r[yk] for r in q]).correlation)
        return np.mean(out), np.min(out), np.max(out)
    for xk, yk in [('dprime', 'ap_pca'), ('rho', 'ap_pca'), ('naive', 'ap_pca'), ('pi', 'ap_pca'), ('kappa', 'lev'), ('kappa', 'wc_pca'), ('dprime', 'ap_relu')]:
        print('  Spearman across the 6 conditions within each fold/draw, %s vs %s: mean %.2f (min %.2f, max %.2f)' % (xk, yk, *within(xk, yk)))
    print('  pooled Spearman over 72 fits: dprime vs AP_pca %.2f | rho vs AP_pca %.2f | kappa vs leverage %.2f' % (
        spearmanr([r['dprime'] for r in R], [r['ap_pca'] for r in R]).correlation, spearmanr([r['rho'] for r in R], [r['ap_pca'] for r in R]).correlation,
        spearmanr([r['kappa'] for r in R], [r['lev'] for r in R]).correlation))
print('\nJSON', json.dumps(rows))
