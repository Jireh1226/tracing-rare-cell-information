"""Stage 3 evaluation: every outcome for the saved models of one marrow unit, and the all-gene reference of a fold. CPU only.

Nothing here feeds back into fitting or selection. Validation and test sites are read here and only here.
The readouts and measures are those of Stage 2: the logistic readout (classify), the joint three-marker ridge readout,
the model's own decoder, and the separation of fitted and unseen cells with a fixed pooling weight.
Usage: s3_eval.py unit FOLD DRAW
       s3_eval.py reference FOLD       the same logistic readout on all genes (claim M2), once per fold
"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import fw
import s3_common as s3
from s1_marker_input import arrays, fit_ridge, dmse          # existing ridge readout and its selection rule
from s2_rarity_grid import classify                         # existing logistic readout
from s2_eval import identification                          # AP per held-out donor, equal weight


def setup(k):
    x, meta = s3.load()
    ix = s3.fold_rows(meta, k)
    g = s3.target_labels()
    d = {q: meta['batch'][v] for q, v in ix.items()}          # one batch is one donor at one site
    y = {q: g[v].astype(int) for q, v in ix.items()}
    assert all(y['test'][d['test'] == b].sum() > 0 for b in np.unique(d['test']))
    return x, meta, ix, g, d, y


def reference(k):
    started = time.monotonic()
    x, meta, ix, g, d, y = setup(k)
    dest = s3.S3 / 'reference'
    dest.mkdir(exist_ok=True)
    out_path = dest / f'{s3.SITES[k]}.json'
    assert not out_path.exists(), 'this reference exists; it is fitted once'
    files = [Path(__file__).resolve(), fw.HERE / 'scripts/s3_common.py', fw.HERE / 'scripts/s2_eval.py', fw.HERE / 'scripts/fw.py', fw.EXT / 'scripts/s2_rarity_grid.py',
             fw.REVIEW / 'scripts/d_readouts.py', s3.PREP / 'log_cpm.npz', s3.PREP / 'metadata.npz', s3.S3 / 'labels_cd1c.npz', s3.S3 / 'ADDENDUM.md']
    hashes = {str(p): fw.sha(p) for p in files}
    z = {q: x[v].toarray().astype(np.float64) for q, v in ix.items()}
    res, p = classify(z, y, d['validation'], d['test'])
    out = {'fold': k, 'test_site': s3.SITES[k], 'utc_start': datetime.now(timezone.utc).isoformat(), 'source_hashes': hashes, 'genes': int(x.shape[1]),
           'cells': {q: int(len(v)) for q, v in ix.items()}, 'target_cells': {q: int(v.sum()) for q, v in y.items()}, 'selection': res['selection'],
           **identification(p, y['test'], d['test'], None)}
    assert abs(out['AP'] - res['AP']) < 1e-12 and all(fw.sha(q) == h for q, h in hashes.items())
    out['seconds'] = time.monotonic() - started
    fw.write_json(out_path, out)
    print('REFERENCE_DONE', s3.SITES[k], 'C %g | %.0f s' % (res['selection']['C'], out['seconds']), flush=True)


def unit(k, r):
    started = time.monotonic()
    name = s3.unit_name(k, r)
    x, meta, ix, g, d, y = setup(k)
    src = s3.S3 / f'fits/{name}'
    assert (src / 'FIT_DONE.json').exists(), 'fits are not complete'
    dest = src / 'eval'
    dest.mkdir(exist_ok=False)
    files = [Path(__file__).resolve(), fw.HERE / 'scripts/s3_common.py', fw.HERE / 'scripts/s2_eval.py', fw.HERE / 'scripts/fw.py', fw.EXT / 'scripts/s2_rarity_grid.py',
             fw.EXT / 'scripts/s1_marker_input.py', fw.REVIEW / 'scripts/d_readouts.py', s3.PREP / 'log_cpm.npz', s3.PREP / 'metadata.npz', s3.S3 / 'labels_cd1c.npz',
             s3.S3 / f'samples/{name}.npz', s3.S3 / f'spectra/{name}.json', s3.S3 / 'ADDENDUM.md', fw.HERE / 'stage2/FROZEN_VALUES.json'] + sorted(src.glob('models_*.npz'))
    hashes = {str(p): fw.sha(p) for p in files}
    fw.write_json(dest / 'BEFORE_EVALUATION.json', {'utc': datetime.now(timezone.utc).isoformat(), 'fold': k, 'draw': r, 'source_hashes': hashes})
    sets = s3.load_unit(k, r)
    conds, sp = s3.conditions(k, r)
    mk = s3.marker_index(meta['gene_symbol'])
    xs = {q: x[v].tocsc() for q, v in ix.items()}
    ym = {q: xs[q][:, mk].toarray().astype(float) for q in ix}
    t = {q: y[q].astype(bool) for q in ix}
    order = np.argsort(ix['training'])
    pos = lambda rows: order[np.searchsorted(ix['training'][order], rows)]          # rows of the cell table -> rows of the training codes
    idx, is_t = s3.sample_rows(sets)
    fit_pos, un_t, un_o = pos(idx), pos(sets['unseen_t']), pos(sets['unseen_o'])
    n1, n = int(is_t.sum()), len(idx)
    a_t = fw.pooling_weight(n1, n - n1)
    constant = dmse(ym['test'], np.broadcast_to(ym['training'][t['training']].mean(0), ym['test'].shape), d['test'], t['test'])
    records = []
    for cname, (share, dims) in conds.items():
        mod = np.load(src / f'models_{cname}.npz')
        assert np.array_equal(mod['cell_id'], meta['cell_id'][idx]) and np.array_equal(mod['weighted_group'], is_t)
        wts = mod['weights'].astype(np.float64)
        comp, mu = mod['components'].astype(np.float64), mod['mean'].astype(np.float64)
        info = {'unit': name, 'fold': k, 'draw': r, 'test_site': s3.SITES[k], 'condition': cname, 'cells': n, 'group_cells': n1,
                'loss_share': float(wts[is_t].sum() / wts.sum()), 'weighted': bool(wts.max() > wts.min() + 1e-12), 'epochs': int(mod['epochs']),
                'pca_residual': float(mod['pca_residual']), 'tau2': sp['tau2'], 'constant_reference_marker_mse': constant,
                'unseen_target_cells': int(len(un_t)), 'unseen_other_cells': int(len(un_o))}
        reps = [('pca', dd, comp[:dd], mu - comp[:dd].T @ (comp[:dd] @ mu), False) for dd in dims]
        reps += [('relu', dd, mod[f'W_{dd}'].astype(np.float64), mod[f'b_{dd}'].astype(np.float64), True) for dd in dims]
        for rep, dd, w, b, relu in reps:
            t0 = time.monotonic()
            rec = {**info, 'representation': rep, 'd': dd, 'index': sp['index'][cname][str(dd)], 'band': sp['band'][cname][str(dd)]}
            z = {q: np.asarray(xs[q] @ w.T) for q in ix}
            _, p = classify(z, y, d['validation'], d['test'])                       # identification: the existing logistic readout
            rec.update(identification(p, y['test'], d['test'], None))
            zs, yt, ymean, ysd = arrays(z, ym)                                      # encoder against decoder
            coef, sel = fit_ridge(zs, yt, ym['validation'], d['validation'], t['validation'], ymean, ysd)
            pred = (zs['test'] @ coef) * ysd + ymean
            orig = z['test'] @ w[:, mk] + b[mk]
            if relu:
                orig = np.maximum(orig, 0)
            rec['primary'] = {'decoder_marker_mse': dmse(ym['test'], orig, d['test'], t['test']), 'ridge_marker_mse': dmse(ym['test'], pred, d['test'], t['test']),
                              'ridge_clipped_marker_mse': dmse(ym['test'], np.maximum(pred, 0), d['test'], t['test']), 'ridge_selection': sel}
            zt = z['training']                                                      # fitted against unseen cells of the fitting batches
            fit = fw.separation(zt[fit_pos[is_t]], zt[fit_pos[~is_t]], a_t)
            uns = fw.separation(zt[un_t], zt[un_o], a_t)
            rec['separation'] = {'fitted': fit, 'unseen': uns}
            rec['G'] = fw.gap_ratio(fit, uns)
            if rep == 'pca':
                lev = fw.weighted_leverage(zt[fit_pos] - comp[:dd] @ mu, wts, mod['eigenvalues'].astype(np.float64), dd)
                rec['leverage_group'], rec['leverage_expected'] = float(lev[is_t].sum()), info['loss_share'] * dd
            rec['seconds'] = time.monotonic() - t0
            records.append(rec)
            print('EVAL', name, '%-5s %-5s d=%-3d AP %.3f | G %s | decoder %.2f ridge %.2f | %.0fs' % (
                cname, rep, dd, rec['AP'], '%.2f' % rec['G'] if rec['G'] else 'n/a', rec['primary']['decoder_marker_mse'], rec['primary']['ridge_marker_mse'], rec['seconds']), flush=True)
        fw.write_json(dest / 'RESULTS.json', records)
    assert all(fw.sha(p) == h for p, h in hashes.items())
    import sklearn
    fw.write_json(dest / 'EVAL_DONE.json', {'status': 'complete', 'records': len(records), 'seconds': time.monotonic() - started, 'unchanged_inputs': hashes,
                                            'batches': {q: np.unique(v).tolist() for q, v in d.items()}, 'numpy': np.__version__, 'sklearn': sklearn.__version__})
    print('EVAL_DONE', name, round(time.monotonic() - started), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'reference':
        reference(int(sys.argv[2]))
    else:
        unit(int(sys.argv[2]), int(sys.argv[3]))
