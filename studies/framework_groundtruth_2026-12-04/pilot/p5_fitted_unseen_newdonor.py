# Read-only exploratory pilot 2 on SAVED Step 2 PCA fits: where does the captured separation fail to carry over?
# fitted cells -> unseen cells of the same donors -> validation donors. Test donors are not read. Prints only.
import sys, json, time, numpy as np
from pathlib import Path
ROOT = Path('/work/rare-cell-study')
sys.path.insert(0, str(ROOT / 'claude_review_20261118/scripts'))
from common import meta, fold, _cache
OUT = ROOT / 'robustness_extension_2026-11-19/step2_rarity/output'
m = meta(); labels, donors = m['celltype.l2'], m['donor']
CONDS = ['C', 'A', 'B', 'E', 'CW', 'AW']
mean = lambda x: np.asarray(x.mean(0)).ravel()
def dprime(zt, zo):
    S = ((zt - zt.mean(0)).T @ (zt - zt.mean(0)) + (zo - zo.mean(0)).T @ (zo - zo.mean(0))) / (len(zt) + len(zo) - 2)
    dz = zt.mean(0) - zo.mean(0); return float(np.sqrt(dz @ np.linalg.solve(S, dz)))
def share(V, da, db):
    """Captured share of the squared mean difference from two independent estimates (cross-products cancel sampling noise)."""
    return float((V @ da) @ (V @ db) / (da @ db)), float(da @ db)
rows = []; t0 = time.time()
for f in range(4):
    ix, genes, xg, symbols = fold(f)
    tr, val = ix['training'], ix['validation']
    for target in ['gdT', 'MAIT']:
        for r in range(3):
            dest = OUT / target / f'fold{f}_draw{r}'; samp = np.load(dest / 'samples.npz')
            res = json.load(open(dest / 'RESULTS.json'))
            used = set()
            for c in CONDS: used |= set(np.array([_cache['ci'][x] for x in samp[c]]).tolist())
            rng = np.random.default_rng(900 + 10 * f + r)
            un_t = np.array([i for i in tr[labels[tr] == target] if i not in used]); un_o = np.array([i for i in tr[labels[tr] != target] if i not in used])
            un_o = rng.permutation(un_o)[:20000]; un_t = rng.permutation(un_t)
            h = len(un_t) // 2
            xa, xb, xo = xg[un_t[:h]], xg[un_t[h:]], xg[un_o]
            mo_un = mean(xo); da, db = mean(xa) - mo_un, mean(xb) - mo_un
            vt = val[labels[val] == target]; vo = val[labels[val] != target]; vt = rng.permutation(vt); hv = len(vt) // 2
            mvo = mean(xg[vo]); dva, dvb = mean(xg[vt[:hv]]) - mvo, mean(xg[vt[hv:]]) - mvo
            for c in CONDS:
                mod = np.load(dest / f'models_{c}.npz'); V = mod['components'].astype(np.float64)
                idx = np.array([_cache['ci'][x] for x in samp[c]]); is_t = labels[idx] == target
                xi = xg[idx]; d_in = mean(xi[is_t]) - mean(xi[~is_t])
                zin = np.asarray(xi @ V.T)
                zun_t, zun_o = np.asarray(xg[un_t] @ V.T), np.asarray(xo @ V.T)
                zv_t, zv_o = np.asarray(xg[vt] @ V.T), np.asarray(xg[vo] @ V.T)
                rec = {q['representation']: q for q in res if q['condition'] == c}['pca']
                s_un, n_un = share(V, da, db); s_val, n_val = share(V, dva, dvb)
                rows.append(dict(target=target, fold=f, draw=r, cond=c, n_unseen_t=len(un_t), n_val_t=len(vt),
                                 rho_in=float((V @ d_in) @ (V @ d_in) / (d_in @ d_in)), rho_un=s_un, rho_val=s_val, d2_in=float(d_in @ d_in), d2_un=n_un, d2_val=n_val,
                                 cross=float((V @ da) @ (V @ dva) / (da @ dva)), cos_un_val=float(da @ dva / np.sqrt(n_un * n_val)),
                                 dp_in=dprime(zin[is_t], zin[~is_t]), dp_un=dprime(zun_t, zun_o), dp_val=dprime(zv_t, zv_o), ap=rec['target']['AP']))
    print('fold', f, round(time.time() - t0), 's', flush=True)
for target in ['gdT', 'MAIT']:
    R = [r for r in rows if r['target'] == target]
    print('\n=====', target, '| unseen same-donor target cells per fit: %d to %d | validation target cells: %d to %d' % (min(r['n_unseen_t'] for r in R), max(r['n_unseen_t'] for r in R), min(r['n_val_t'] for r in R), max(r['n_val_t'] for r in R)))
    print('squared mean difference: in-sample (A, includes sampling noise) %.0f | unseen same donors (noise-free cross-product) %.0f | validation donors %.0f | cosine between training-donor and validation-donor differences %.3f' % (
        np.mean([r['d2_in'] for r in R if r['cond'] == 'A']), np.mean([r['d2_un'] for r in R]), np.mean([r['d2_val'] for r in R]), np.mean([r['cos_un_val'] for r in R])))
    print('cond | captured share of squared mean difference: fitted / unseen same donors / validation donors | code separation d-prime: fitted / unseen / validation | AP test')
    for c in CONDS:
        q = [r for r in R if r['cond'] == c]; g = lambda k: np.mean([r[k] for r in q])
        print('%-3s | %.3f / %.3f / %.3f | %.2f / %.2f / %.2f | %.3f' % (c, g('rho_in'), g('rho_un'), g('rho_val'), g('dp_in'), g('dp_un'), g('dp_val'), g('ap')))
print('\nJSON', json.dumps(rows))
