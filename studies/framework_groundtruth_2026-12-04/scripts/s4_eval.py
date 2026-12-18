"""Stage 4 evaluation: every outcome for the saved models of one unit of the kidney-cancer sections, and the all-gene
reference of a fold. CPU only. Descriptive: no claim of SPEC.md is decided here.

Nothing here feeds back into fitting or selection. Validation and test sections are read here and only here.
Measures: identification (the existing logistic readout, AP per test section), separation of marked from other spots for
fitted, unseen and test-section spots with the fixed pooling weight of the 0.5% sample, and recall of interior and border
marked spots when each test section's k highest-scoring spots are called, k being its number of marked spots.
Usage: s4_eval.py unit FOLD DRAW
       s4_eval.py reference FOLD       the same logistic readout on all genes, once per fold
"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import fw
import s4_common as s4
from s2_rarity_grid import classify                         # existing logistic readout
from s2_eval import identification                          # AP per held-out section, equal weight


def setup(k):
    x, meta = s4.load()
    ix = s4.fold_rows(meta, k)
    g = s4.target_labels()
    d = {q: meta['section'][v] for q, v in ix.items()}          # one section is one sample code
    y = {q: g[v].astype(int) for q, v in ix.items()}
    assert all(y[q][d[q] == b].sum() > 0 for q in ('validation', 'test') for b in np.unique(d[q]))
    return x, meta, ix, g, d, y


def spatial(p, y, sections, border, structure):
    """Interior and border marked spots called, as [called, all], pooled over the test sections and per section; and each
    structure with its size and the number of its spots called."""
    out = {'interior': [0, 0], 'border': [0, 0], 'by_section': {}, 'structures': []}
    for s in np.unique(sections):
        m = sections == s
        ys, ps, bs, cs = y[m].astype(bool), p[m], border[m], structure[m]
        called = np.zeros(len(ps), bool)
        called[np.argsort(-ps, kind='stable')[:int(ys.sum())]] = True
        hit = called & ys
        row = {'marked': int(ys.sum()), 'interior': [int((hit & ~bs).sum()), int((ys & ~bs).sum())], 'border': [int((hit & bs).sum()), int((ys & bs).sum())]}
        out['by_section'][str(s)] = row
        for q in ('interior', 'border'):
            out[q] = [out[q][0] + row[q][0], out[q][1] + row[q][1]]
        out['structures'] += [{'section': str(s), 'structure': int(c), 'spots': int((ys & (cs == c)).sum()), 'called': int((hit & (cs == c)).sum())} for c in np.unique(cs[ys])]
    return out


def reference(k):
    started = time.monotonic()
    x, meta, ix, g, d, y = setup(k)
    dest = s4.S4 / 'reference'
    dest.mkdir(exist_ok=True)
    out_path = dest / f'fold{k}.json'
    assert not out_path.exists(), 'this reference exists; it is fitted once'
    files = [Path(__file__).resolve(), fw.HERE / 'scripts/s4_common.py', fw.HERE / 'scripts/s2_eval.py', fw.HERE / 'scripts/fw.py', fw.EXT / 'scripts/s2_rarity_grid.py',
             fw.REVIEW / 'scripts/d_readouts.py', s4.PREP / 'log_cpm.npz', s4.PREP / 'metadata.npz', s4.S4 / 'ADDENDUM.md']
    hashes = {str(p): fw.sha(p) for p in files}
    z = {q: x[v].toarray().astype(np.float64) for q, v in ix.items()}
    res, p = classify(z, y, d['validation'], d['test'])
    te = ix['test']
    out = {'fold': k, 'test_sections': sorted(set(d['test'])), 'utc_start': datetime.now(timezone.utc).isoformat(), 'source_hashes': hashes, 'genes': int(x.shape[1]),
           'spots': {q: int(len(v)) for q, v in ix.items()}, 'marked_spots': {q: int(v.sum()) for q, v in y.items()}, 'selection': res['selection'],
           **identification(p, y['test'], d['test'], None), 'spatial': spatial(p, y['test'], d['test'], meta['border'][te], meta['structure'][te])}
    assert abs(out['AP'] - res['AP']) < 1e-12 and all(fw.sha(q) == h for q, h in hashes.items())
    np.savez_compressed(dest / f'fold{k}_test_scores.npz', spot_id=meta['spot_id'][te], marked=y['test'], score=p.astype(np.float32))
    out['seconds'] = time.monotonic() - started
    fw.write_json(out_path, out)
    print('REFERENCE_DONE fold', k, 'C %g | %.0f s' % (res['selection']['C'], out['seconds']), flush=True)


def unit(k, r):
    started = time.monotonic()
    name = s4.unit_name(k, r)
    x, meta, ix, g, d, y = setup(k)
    src = s4.S4 / f'fits/{name}'
    assert (src / 'FIT_DONE.json').exists(), 'fits are not complete'
    dest = src / 'eval'
    dest.mkdir(exist_ok=False)
    files = [Path(__file__).resolve(), fw.HERE / 'scripts/s4_common.py', fw.HERE / 'scripts/s2_eval.py', fw.HERE / 'scripts/fw.py', fw.EXT / 'scripts/s2_rarity_grid.py',
             fw.REVIEW / 'scripts/d_readouts.py', s4.PREP / 'log_cpm.npz', s4.PREP / 'metadata.npz', s4.S4 / f'samples/{name}.npz', s4.S4 / f'spectra/{name}.json',
             s4.S4 / 'ADDENDUM.md', fw.HERE / 'stage2/FROZEN_VALUES.json'] + sorted(src.glob('models_*.npz'))
    hashes = {str(p): fw.sha(p) for p in files}
    fw.write_json(dest / 'BEFORE_EVALUATION.json', {'utc': datetime.now(timezone.utc).isoformat(), 'fold': k, 'draw': r, 'source_hashes': hashes})
    sets = s4.load_unit(k, r)
    conds, sp = s4.conditions(k, r)
    xs = {q: x[v].tocsc() for q, v in ix.items()}
    t = {q: y[q].astype(bool) for q in ix}
    te = ix['test']
    assert np.all(np.diff(ix['training']) > 0)
    pos = lambda rows: np.searchsorted(ix['training'], rows)                       # rows of the spot table -> rows of the training codes
    un_t, un_o = pos(sets['unseen_t']), pos(sets['unseen_o'])
    a_t = fw.pooling_weight(s4.N_TARGET, s4.N_CELLS - s4.N_TARGET)                  # one pooling weight for every condition
    records, scores = [], {}
    for cname, (share, dims) in conds.items():
        idx, is_t = s4.sample_rows(sets, cname)
        fit_pos = pos(idx)
        assert np.array_equal(ix['training'][fit_pos], idx)
        mod = np.load(src / f'models_{cname}.npz')
        assert np.array_equal(mod['spot_id'], meta['spot_id'][idx]) and np.array_equal(mod['weighted_group'], is_t)
        wts = mod['weights'].astype(np.float64)
        comp, mu = mod['components'].astype(np.float64), mod['mean'].astype(np.float64)
        info = {'unit': name, 'fold': k, 'draw': r, 'condition': cname, 'cells': int(len(idx)), 'group_cells': int(is_t.sum()),
                'loss_share': float(wts[is_t].sum() / wts.sum()), 'weighted': bool(wts.max() > wts.min() + 1e-12), 'epochs': int(mod['epochs']),
                'pca_residual': float(mod['pca_residual']), 'tau2': sp['tau2'], 'unseen_target_cells': int(len(un_t)), 'unseen_other_cells': int(len(un_o))}
        reps = [('pca', dd, comp[:dd]) for dd in s4.DIMS] + [('relu', dd, mod[f'W_{dd}'].astype(np.float64)) for dd in dims]
        for rep, dd, w in reps:
            t0 = time.monotonic()
            rec = {**info, 'representation': rep, 'd': dd, 'index': sp['index'].get(cname, {}).get(str(dd)), 'band': sp['band'].get(cname, {}).get(str(dd))}
            z = {q: np.asarray(xs[q] @ w.T) for q in ix}
            _, p = classify(z, y, d['validation'], d['test'])                       # identification: the existing logistic readout
            rec.update(identification(p, y['test'], d['test'], None))
            zt = z['training']
            fit = fw.separation(zt[fit_pos[is_t]], zt[fit_pos[~is_t]], a_t)
            uns = fw.separation(zt[un_t], zt[un_o], a_t)
            rec['separation'] = {'fitted': fit, 'unseen': uns, 'test': fw.separation(z['test'][t['test']], z['test'][~t['test']], a_t)}
            rec['G'] = fw.gap_ratio(fit, uns)
            rec['spatial'] = spatial(p, y['test'], d['test'], meta['border'][te], meta['structure'][te])
            if rep == 'pca':
                lev = fw.weighted_leverage(zt[fit_pos] - comp[:dd] @ mu, wts, mod['eigenvalues'].astype(np.float64), dd)
                rec['leverage_group'], rec['leverage_expected'] = float(lev[is_t].sum()), info['loss_share'] * dd
            rec['seconds'] = time.monotonic() - t0
            records.append(rec)
            scores[f'{cname}__{rep}__{dd}'] = p.astype(np.float32)
            print('EVAL', name, '%-3s %-5s d=%-3d AP %.3f | G %s | test separation %.2f | interior %d/%d border %d/%d | %.0fs' % (
                cname, rep, dd, rec['AP'], '%.2f' % rec['G'] if rec['G'] else 'n/a', rec['separation']['test']['corrected'],
                *rec['spatial']['interior'], *rec['spatial']['border'], rec['seconds']), flush=True)
        fw.write_json(dest / 'RESULTS.json', records)
    np.savez_compressed(dest / 'TEST_SCORES.npz', spot_id=meta['spot_id'][te], marked=y['test'], **scores)
    assert all(fw.sha(p) == h for p, h in hashes.items())
    import sklearn
    fw.write_json(dest / 'EVAL_DONE.json', {'status': 'complete', 'records': len(records), 'seconds': time.monotonic() - started, 'unchanged_inputs': hashes,
                                            'sections': {q: np.unique(v).tolist() for q, v in d.items()}, 'numpy': np.__version__, 'sklearn': sklearn.__version__})
    print('EVAL_DONE', name, round(time.monotonic() - started), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'reference':
        reference(int(sys.argv[2]))
    else:
        unit(int(sys.argv[2]), int(sys.argv[3]))
