"""Uncompressed reference for claim G2 (SPEC.md section 6): the existing logistic readout on all genes. CPU only.

The readout of Step 2 is fitted on every training-donor cell of a fold with the labels of the population, so it does not
depend on the sample draw: one fit per population and fold. A second fit leaves out the gating genes (check K2).
The readout function is the one used for every code (classify of s2_rarity_grid.py), unchanged; only its input differs.
Test donors are read here.
Usage: s2_reference.py TARGET FOLD
       s2_reference.py --timing FOLD     seconds of one fit at C = 0.001, 1 and 100 on published gdT labels; no held-out cell is scored
"""
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import fw
from common import meta, fold, DATA, RAR
from s2_rarity_grid import classify
from s2_eval import identification


def dense(xg, rows, keep):
    x = xg[rows]
    return (x if keep is None else x[:, keep]).toarray().astype(np.float64)


def timing(f):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    m = meta()
    ix, genes, xg, symbols = fold(f)
    y = (m['celltype.l2'][ix['training']] == 'gdT').astype(int)
    z = dense(xg, ix['training'], None)
    mu, sd = z.mean(0), z.std(0)
    zt = ((z - mu) / np.where(sd > 1e-10, sd, 1)).astype(np.float32)
    del z
    print('TIMING reference: training cells %d, genes %d' % zt.shape, flush=True)
    for c in (.001, 1., 100.):
        t0 = time.monotonic()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            mdl = LogisticRegression(C=c, tol=1e-7, max_iter=5000, solver='lbfgs').fit(zt, y)
        print('TIMING reference C=%g: %.0f s, %d iterations' % (c, time.monotonic() - t0, int(mdl.n_iter_[0])), flush=True)


def main(target, f):
    started = time.monotonic()
    m = meta()
    donors = m['donor']
    ix, genes, xg, symbols = fold(f)
    lab = np.load(fw.HERE / 'stage2/labels_protein.npz')
    assert np.array_equal(lab['cell_id'], m['cell_id'])
    is_target, near = lab[target], lab['near_' + target]
    dest = fw.HERE / 'stage2/reference'
    dest.mkdir(exist_ok=True)
    out_path = dest / f'{target}_fold{f}.json'
    assert not out_path.exists(), 'this reference exists; it is fitted once'
    files = [Path(__file__), fw.HERE / 'scripts/fw.py', fw.HERE / 'scripts/s2_eval.py', fw.EXT / 'scripts/s2_rarity_grid.py', fw.REVIEW / 'scripts/d_readouts.py',
             fw.HERE / 'SPEC.md', DATA / 'log_tcells.npz', DATA / 'metadata.npz', RAR / f'fold{f}/split.npz', fw.HERE / 'stage2/labels_protein.npz']
    hashes = {str(p): fw.sha(p) for p in files}
    d = {k: donors[v] for k, v in ix.items()}
    for a, b in [('training', 'validation'), ('training', 'test'), ('validation', 'test')]:
        assert not set(ix[a]) & set(ix[b]) and not set(d[a]) & set(d[b])
    y = {k: is_target[v].astype(int) for k, v in ix.items()}
    keep = ~np.isin(symbols, fw.GATING_GENES)
    assert int((~keep).sum()) == len(fw.GATING_GENES)
    out = {'target': target, 'fold': f, 'utc_start': datetime.now(timezone.utc).isoformat(), 'source_hashes': hashes,
           'cells': {k: int(len(v)) for k, v in ix.items()}, 'target_cells': {k: int(v.sum()) for k, v in y.items()}}
    probabilities = {}
    for name, kp in [('all_genes', None), ('nogate', keep)]:
        t0 = time.monotonic()
        z = {k: dense(xg, v, kp) for k, v in ix.items()}
        res, p = classify(z, y, d['validation'], d['test'])
        del z
        out[name] = {'genes': int(len(symbols) if kp is None else kp.sum()), 'selection': res['selection'], 'seconds': time.monotonic() - t0,
                     **identification(p, y['test'], d['test'], near[ix['test']])}
        assert abs(out[name]['AP'] - res['AP']) < 1e-12
        probabilities[name] = p.astype(np.float32)
        print('REFERENCE %s fold %d %-9s genes %d | C %g%s | %.0f s' % (target, f, name, out[name]['genes'], res['selection']['C'],
                                                                 ' (edge of the grid)' if res['selection']['boundary'] else '', out[name]['seconds']), flush=True)
    assert all(fw.sha(p) == h for p, h in hashes.items())
    out['seconds'] = time.monotonic() - started
    np.savez_compressed(dest / f'{target}_fold{f}_probabilities.npz', test_ids=m['cell_id'][ix['test']], test_donors=d['test'], test_target=y['test'], **probabilities)
    fw.write_json(out_path, out)
    print('REFERENCE_DONE', target, f, round(out['seconds']), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--timing':
        timing(int(sys.argv[2]))
    else:
        main(sys.argv[1], int(sys.argv[2]))
