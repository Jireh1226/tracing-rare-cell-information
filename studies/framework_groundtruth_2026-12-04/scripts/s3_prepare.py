"""Stage 3 preparation: expression matrix, protein gate for cDC2, site folds and training samples. CPU only, no fitting.

The gate uses antibody values only (CD19, CD11c, CD1c). Published labels are used to stratify the background sample and,
in the printed summary, to describe the gated cells. No expression value and no outcome is read to set a threshold.
Usage: s3_prepare.py     writes stage3/prepared/, stage3/labels_cd1c.npz, stage3/samples/*.npz and stage3/PREPARE.json
"""
import anndata as ad
import numpy as np
from scipy import sparse
from scipy.stats import gaussian_kde

import fw
import s3_common as s3
from f_weighted_large import draw                     # existing stratified sampler

# antibody: window of the centred log-ratio value in which the density minimum is taken (same rule as Stage 2)
GATES = {'CD19': (0., 2.), 'CD11c': (-.75, 1.25), 'CD1c': (.25, 1.75)}
BANDWIDTH = .15


def valley(v, lo, hi, bw=BANDWIDTH):
    """Density minimum inside the window, and whether it is an interior minimum (not at an edge of the window)."""
    grid = np.linspace(lo, hi, 201)
    i = int(np.argmin(gaussian_kde(v, bw_method=bw / v.std())(grid)))
    return float(grid[i]), bool(0 < i < 200)


def thresholds(v, batch, batches, window, mask=None):
    """Per batch: the density minimum where the batch has an interior one; otherwise the median threshold of the batches that do."""
    found = {}
    for b in batches:
        k = (batch == b) if mask is None else (batch == b) & mask
        found[b] = valley(v[k], *window)
    fallback = float(np.median([t for t, ok in found.values() if ok]))
    per = {b: (t if ok else fallback) for b, (t, ok) in found.items()}
    thr = np.zeros(len(v))
    for b in batches:
        thr[batch == b] = per[b]
    return thr, {b: {'threshold': per[b], 'own_density_minimum': found[b][1]} for b in batches}


def main():
    s3.PREP.mkdir(parents=True, exist_ok=False)
    (s3.S3 / 'samples').mkdir(exist_ok=False)
    a = ad.read_h5ad(s3.H5AD)
    ft = a.var['feature_types'].values.astype(str)
    gex, adt = np.flatnonzero(ft == 'GEX'), np.flatnonzero(ft == 'ADT')
    counts = a.layers['counts'].tocsr()
    # expression: log1p of counts per million over the genes of the file, as for the blood data
    x = counts[:, gex].astype(np.float32).tocsr()
    assert (x.data >= 0).all() and np.all(x.data == np.floor(x.data))
    totals = np.asarray(x.sum(axis=1)).ravel()
    assert (totals > 0).all()
    x = x.multiply((1e6 / totals)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    x = x.astype(np.float32)
    sparse.save_npz(s3.PREP / 'log_cpm.npz', x)
    meta = {'cell_id': np.array(a.obs_names, dtype=str), 'batch': a.obs['batch'].values.astype(str), 'site': a.obs['Site'].values.astype(str),
            'donor': a.obs['DonorNumber'].values.astype(str), 'cell_type': a.obs['cell_type'].values.astype(str),
            'gene_symbol': np.array(a.var_names[gex], dtype=str), 'gene_id': a.var['gene_id'].values[gex].astype(str)}
    assert len(set(meta['cell_id'])) == len(meta['cell_id'])
    s3.marker_index(meta['gene_symbol'])
    np.savez_compressed(s3.PREP / 'metadata.npz', **meta)
    # antibodies: centred log-ratio per cell over the 134 antibodies, as for the blood data
    names = np.array(a.var_names[adt], dtype=str)
    c = np.asarray(counts[:, adt].todense(), dtype=np.float64)
    logc = np.log1p(c)
    clr = logc - logc.mean(1, keepdims=True)
    col = {p: i for i, p in enumerate(names)}
    batch, batches = meta['batch'], np.unique(meta['batch'])
    v19, v11, v1c = (clr[:, col[p]] for p in ('CD19', 'CD11c', 'CD1c'))
    t19, i19 = thresholds(v19, batch, batches, GATES['CD19'])
    t11, i11 = thresholds(v11, batch, batches, GATES['CD11c'])
    parent = (v19 < t19) & (v11 > t11)
    t1c, i1c = thresholds(v1c, batch, batches, GATES['CD1c'], mask=parent)
    g = parent & (v1c > t1c)
    np.savez_compressed(s3.S3 / 'labels_cd1c.npz', cell_id=meta['cell_id'], cDC2=g, parent=parent, batches=batches,
                        threshold_cd19=np.array([i19[b]['threshold'] for b in batches]), threshold_cd11c=np.array([i11[b]['threshold'] for b in batches]),
                        threshold_cd1c=np.array([i1c[b]['threshold'] for b in batches]))
    info = {'file': str(s3.H5AD), 'cells': int(x.shape[0]), 'genes': int(x.shape[1]), 'antibodies': int(len(names)),
            'gate': {'rule': 'CD19 below, CD11c above, then CD1c above its threshold among CD19-low CD11c-high cells; thresholds per batch',
                     'windows': {k: list(w) for k, w in GATES.items()}, 'bandwidth': BANDWIDTH, 'CD19': i19, 'CD11c': i11, 'CD1c': i1c},
            'batches': batches.tolist(), 'cells_by_batch': [int((batch == b).sum()) for b in batches],
            'gated_cells': int(g.sum()), 'gated_by_batch': [int((g & (batch == b)).sum()) for b in batches],
            'parent_cells': int(parent.sum()), 'published_cDC2_share_among_gated': float(np.mean(meta['cell_type'][g] == 'cDC2')),
            'published_types_among_gated': {t: int(n) for t, n in zip(*np.unique(meta['cell_type'][g], return_counts=True))},
            'published_cDC2_cells': int((meta['cell_type'] == 'cDC2').sum()), 'folds': [], 'units': []}
    strata = np.char.add(np.char.add(batch, '|'), meta['cell_type'])
    for k in range(4):
        ix = s3.fold_rows(meta, k)
        tr = ix['training']
        by = lambda rows: {b: int((g[rows] & (batch[rows] == b)).sum()) for b in np.unique(batch[rows])}
        info['folds'].append({'test_site': s3.SITES[k], 'validation_site': s3.SITES[(k + 1) % 4], 'cells': {q: int(len(v)) for q, v in ix.items()},
                              'target_cells': {q: int(g[v].sum()) for q, v in ix.items()}, 'target_by_batch': {q: by(v) for q, v in ix.items()},
                              'unseen_target_cells': int(g[tr].sum()) - s3.N_TARGET, 'enough_unseen_target_cells': bool(g[tr].sum() - s3.N_TARGET >= s3.MIN_UNSEEN_TARGET)})
        for r in range(3):
            rng = np.random.default_rng([20261205, k, r])
            out = {'target': np.sort(draw(tr[g[tr]], batch, s3.N_TARGET, rng)),
                   'other': np.sort(draw(tr[~g[tr]], strata, s3.N_CELLS - s3.N_TARGET, rng))}
            used = np.r_[out['target'], out['other']]
            free = np.setdiff1d(tr, used)
            out['unseen_t'] = np.sort(free[g[free]])
            out['unseen_o'] = np.sort(rng.permutation(free[~g[free]])[:20000])
            assert len(set(used)) == len(used) == s3.N_CELLS and not set(out['unseen_t']) & set(used) and not set(out['unseen_o']) & set(used)
            np.savez_compressed(s3.S3 / f'samples/{s3.unit_name(k, r)}.npz', **{q: meta['cell_id'][v] for q, v in out.items()})
            info['units'].append({'unit': s3.unit_name(k, r), 'fitted_target': int(len(out['target'])), 'fitted_other': int(len(out['other'])),
                                  'unseen_target': int(len(out['unseen_t'])), 'unseen_other': int(len(out['unseen_o']))})
    fw.write_json(s3.S3 / 'PREPARE.json', info)
    print('cells %d genes %d antibodies %d' % (x.shape[0], x.shape[1], len(names)))
    print('batches          ', ' '.join('%6s' % b for b in batches))
    for name, i in [('CD19', i19), ('CD11c', i11), ('CD1c', i1c)]:
        print('%-6s threshold ' % name, ' '.join('%6.2f' % i[b]['threshold'] for b in batches), '| own density minimum:', ''.join('y' if i[b]['own_density_minimum'] else 'n' for b in batches))
    print('gated by batch   ', ' '.join('%6d' % n for n in info['gated_by_batch']), '| total', info['gated_cells'], '| carry the published cDC2 label %.3f' % info['published_cDC2_share_among_gated'])
    print('published types among gated:', info['published_types_among_gated'])
    for f in info['folds']:
        print('test %s validation %s | cells %s | target cells %s | unseen target cells %d | test target by batch %s | validation %s' % (
            f['test_site'], f['validation_site'], f['cells'], f['target_cells'], f['unseen_target_cells'], f['target_by_batch']['test'], f['target_by_batch']['validation']))


if __name__ == '__main__':
    main()
