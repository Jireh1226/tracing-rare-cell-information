"""Stage 4 pre-pass, CPU: the framework's predictions for the kidney-cancer sections, from fitted sections only.

Per unit (Part C): eigenvalues of the unweighted covariance of the 0.5% training sample and the spread of its marked
spots, which give the index and band of the weighted condition and the largest safe loss share.
Per fold (Part B): the separation that the leading d directions retain when the fitted sections are weighted to a 0.5%
share of marked spots and at their natural share. Computed on all labelled spots of the fitted sections, with the fixed
pooling weight of the 0.5% sample, so that it is the quantity later measured on the test sections.
Also per fold: the mean difference of border spots as a fraction of the mean difference of interior spots.
Nothing held out is read and no model of the grid is fitted.
Usage: s4_spectra.py FOLD        (the fold's pool predictions and its three draws)
"""
import json
import sys
import time

import numpy as np
import torch

import fw
import s4_common as s4


def eigenvalues(xs):
    a = torch.as_tensor(xs.toarray(), dtype=torch.float64)
    a.sub_(a.mean(0)).div_(len(a) ** .5)
    g = a.T @ a if a.shape[0] >= a.shape[1] else a @ a.T
    del a
    return torch.linalg.eigvalsh(g).flip(0)[:fw.N_EIGENVALUES].clamp_min(0).numpy()


def leading_directions(xp, w, k):
    """Leading k eigenvectors (rows) and eigenvalues of the weighted covariance of the spots xp with weights w."""
    a = torch.as_tensor(xp.toarray(), dtype=torch.float64)
    wn = torch.as_tensor(w / w.sum())
    a.sub_((wn[:, None] * a).sum(0)).mul_(wn.sqrt()[:, None])
    if a.shape[0] >= a.shape[1]:
        ev, v = torch.linalg.eigh(a.T @ a)
        ev, v = ev.flip(0)[:k].clamp_min(0), v.flip(1)[:, :k].contiguous()
    else:
        ev, u = torch.linalg.eigh(a @ a.T)
        ev, u = ev.flip(0)[:k].clamp_min(0), u.flip(1)[:, :k].contiguous()
        v = (a.T @ u) / ev.sqrt()
    resid = float(torch.linalg.norm(a.T @ (a @ v) - v * ev) / torch.linalg.norm(ev))
    assert resid < 1e-8, resid
    return v.T.numpy(), ev.numpy()


def pool_predictions(x, meta, tr):
    g, border = meta['label'][tr] == 1, meta['border'][tr]
    xp = x[tr]
    a_t = fw.pooling_weight(s4.N_TARGET, s4.N_CELLS - s4.N_TARGET)
    out = {'pool_spots': int(len(tr)), 'pool_marked': int(g.sum()), 'share_natural': float(g.mean()), 'pooling_weight': a_t, 'predicted_separation': {}}
    mean = lambda rows: np.asarray(xp[rows].mean(0)).ravel()
    delta = mean(g) - mean(~g)
    for name, share in [('low', s4.SHARE_LOW), ('natural', None)]:
        pi = s4.SHARE_LOW if share else float(g.mean())
        v, ev = leading_directions(xp, fw.share_weights(g, share), max(s4.DIMS))
        z = np.asarray(xp @ v.T)
        proj = v @ delta
        out['predicted_separation'][name] = {'loss_share': pi}
        for d in s4.DIMS:
            dd = float(np.sum(proj[:d] ** 2 / ev[:d]))                    # D_d of Part B
            sep = fw.separation(z[g][:, :d], z[~g][:, :d], a_t)
            out['predicted_separation'][name][str(d)] = {'corrected': sep['corrected'], 'raw': sep['raw'], 'part_b_identity': float(np.sqrt(dd / (1 - pi * (1 - pi) * dd))),
                                                         'share_of_squared_mean_difference_kept': float(proj[:d] @ proj[:d] / (delta @ delta))}
    out['predicted_ratio'] = {str(d): out['predicted_separation']['low'][str(d)]['corrected'] / out['predicted_separation']['natural'][str(d)]['corrected'] for d in s4.DIMS}
    d_int, d_bor = mean(g & ~border) - mean(~g), mean(g & border) - mean(~g)
    out['border'] = {'interior_spots': int((g & ~border).sum()), 'border_spots': int((g & border).sum()),
                     'border_difference_as_fraction_of_interior': float(d_bor @ d_int / (d_int @ d_int))}
    return out


def main(k):
    dest = s4.S4 / 'spectra'
    dest.mkdir(exist_ok=True)
    x, meta = s4.load()
    fz = json.loads((fw.HERE / 'stage2/FROZEN_VALUES.json').read_text())
    tr = s4.fold_rows(meta, k)['training']
    t0 = time.monotonic()
    pool = {'fold': k, **pool_predictions(x, meta, tr)}
    pool['seconds'] = time.monotonic() - t0
    fw.write_json(dest / f'fold{k}_pool.json', pool)
    ps = pool['predicted_separation']
    print('POOL fold %d | spots %d marked %d | predicted separation at 0.5%% and natural share: %s | ratio %s | border fraction %.2f | %.0f s' % (
        k, pool['pool_spots'], pool['pool_marked'], ' '.join('d=%d %.2f %.2f' % (d, ps['low'][str(d)]['corrected'], ps['natural'][str(d)]['corrected']) for d in s4.DIMS),
        ' '.join('%.2f' % pool['predicted_ratio'][str(d)] for d in s4.DIMS), pool['border']['border_difference_as_fraction_of_interior'], pool['seconds']), flush=True)
    trs = set(tr.tolist())
    for r in range(3):
        t0 = time.monotonic()
        sets = s4.load_unit(k, r)
        assert all(set(v.tolist()) <= trs for v in sets.values())
        idx, is_t = s4.sample_rows(sets, 'A')
        n1, n = int(is_t.sum()), len(idx)
        assert (n1, n) == (s4.N_TARGET, s4.N_CELLS) and np.array_equal(is_t, s4.target_labels()[idx])
        ev = eigenvalues(x[idx])
        tau2 = fw.target_spread(x[sets['target']])
        index = {'A': {d: fw.index(n1 / n, n1, tau2, ev, d) for d in s4.DIMS}, 'AW': {d: fw.index(s4.SHARE_HIGH, n1, tau2, ev, d) for d in s4.DIMS}}
        out = {'unit': s4.unit_name(k, r), 'fold': k, 'draw': r, 'cells': n, 'target_cells': n1, 'genes': int(x.shape[1]), 'tau2': tau2, 'eigenvalues': ev.tolist(),
               'share_natural_sample': n1 / n, 'marked_in_natural_frequency_sample': int(len(sets['f_target'])),
               'index': {c: {str(d): v for d, v in q.items()} for c, q in index.items()},
               'band': {c: {str(d): s4.band(v) for d, v in q.items()} for c, q in index.items()},
               'share_safe': {str(d): fz['m_safe'] * n1 * float(ev[d]) / tau2 for d in s4.DIMS},
               'cells_needed_for_5_percent': {str(d): s4.SHARE_HIGH * tau2 / (fz['m_safe'] * float(ev[d])) for d in s4.DIMS},
               'seconds': time.monotonic() - t0}
        fw.write_json(dest / f'{s4.unit_name(k, r)}.json', out)
        print('SPECTRA', s4.unit_name(k, r), 'tau2 %.0f | eigenvalue d+1 at d = 5, 10, 50: %s | index at 5%% %s | largest safe share %s | %.0f s' % (
            tau2, ' '.join('%.2f' % ev[d] for d in s4.DIMS), ' '.join('%.2f' % index['AW'][d] for d in s4.DIMS),
            ' '.join('%.4f' % out['share_safe'][str(d)] for d in s4.DIMS), out['seconds']), flush=True)
    print('SPECTRA_DONE', k, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(12)
    main(int(sys.argv[1]))
