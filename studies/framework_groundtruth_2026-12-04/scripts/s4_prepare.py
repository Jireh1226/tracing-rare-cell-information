"""Stage 4 preparation: expression matrix, spot labels, border spots and structures, section folds and training samples.

CPU only, no fitting. Labels come from the deposited annotation files and positions from the Visium position files.
Folds and samples are set from spot and label counts; no expression value and no outcome is read to set them.
Usage: s4_prepare.py     writes stage4/prepared/, stage4/samples/*.npz and stage4/PREPARE.json
"""
import csv
import gzip

import h5py
import numpy as np
from scipy import sparse

import fw
import s4_common as s4


def read_section(name, gsm):
    stem = str(s4.DATA / f'{gsm}_{name}')
    with h5py.File(stem + '_filtered_feature_bc_matrix.h5', 'r') as f:
        m = f['matrix']
        shape = tuple(int(v) for v in m['shape'][:])
        counts = sparse.csc_matrix((m['data'][:], m['indices'][:], m['indptr'][:]), shape=shape).T.tocsr()
        bc = np.array([b.decode() for b in m['barcodes'][:]])
        gid = np.array([b.decode() for b in m['features/id'][:]])
        sym = np.array([b.decode() for b in m['features/name'][:]])
        assert set(m['features/feature_type'][:]) == {b'Gene Expression'}
    with gzip.open(stem + '_TLS_annotation.csv.gz', 'rt') as f:
        rows = list(csv.reader(f))
    assert rows[0] == ['Barcode', 'TLS_2_cat']
    ann = dict(rows[1:])
    assert set(ann) == set(bc) and len(ann) == len(bc) and set(ann.values()) <= {'TLS', 'NO_TLS', ''}
    with gzip.open(stem + '_tissue_positions_list.csv.gz', 'rt') as f:
        pos = {r[0]: (int(r[1]), int(r[2]), int(r[3])) for r in csv.reader(f)}
    assert all(pos[b][0] == 1 for b in bc)
    label = np.array([{'TLS': 1, 'NO_TLS': 0, '': -1}[ann[b]] for b in bc], dtype=np.int8)
    return counts, bc, gid, sym, label, np.array([pos[b][1] for b in bc]), np.array([pos[b][2] for b in bc])


def structures(label, row, col):
    """Border flag and structure number of each marked spot of one section.

    Neighbours on the Visium grid: the same row two columns away and the adjacent rows one column away. A marked spot is a
    border spot when any of its six neighbouring positions is not a marked spot (unmarked, unlabelled or outside the
    tissue), and an interior spot otherwise. A structure is a connected set of marked spots."""
    at = {(r, c): i for i, (r, c) in enumerate(zip(row.tolist(), col.tolist()))}
    assert len(at) == len(row)
    nb = lambda i: [at.get((int(row[i]) + dr, int(col[i]) + dc)) for dr, dc in ((0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1))]
    marked = label == 1
    border, comp, n = np.zeros(len(label), bool), np.full(len(label), -1), 0
    for i in np.flatnonzero(marked):
        border[i] = any(j is None or not marked[j] for j in nb(i))
    for i in np.flatnonzero(marked):
        if comp[i] >= 0:
            continue
        stack, comp[i] = [i], n
        while stack:
            for j in nb(stack.pop()):
                if j is not None and marked[j] and comp[j] < 0:
                    comp[j] = n
                    stack.append(j)
        n += 1
    return border, comp


def main():
    s4.PREP.mkdir(parents=True, exist_ok=False)
    (s4.S4 / 'samples').mkdir(exist_ok=False)
    parts, cols, genes = [], {q: [] for q in ('spot_id', 'section', 'label', 'border', 'structure', 'row', 'col')}, None
    for name, gsm in s4.SECTIONS.items():
        counts, bc, gid, sym, label, row, col = read_section(name, gsm)
        genes = genes or (gid, sym)
        assert np.array_equal(gid, genes[0])
        border, comp = structures(label, row, col)
        parts.append(counts)
        for q, v in zip(cols, (np.char.add(name + ':', bc), np.full(len(bc), name), label, border, comp, row, col)):
            cols[q].append(v)
    meta = {q: np.concatenate(v) for q, v in cols.items()}
    assert len(set(meta['spot_id'])) == len(meta['spot_id'])
    # expression: log1p of counts per million over the genes of the file, as for the blood and marrow data
    x = sparse.vstack(parts).astype(np.float32).tocsr()
    assert (x.data >= 0).all() and np.all(x.data == np.floor(x.data))
    totals = np.asarray(x.sum(axis=1)).ravel()
    assert (totals > 0).all()
    x = x.multiply((1e6 / totals)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    x = x.astype(np.float32)
    sparse.save_npz(s4.PREP / 'log_cpm.npz', x)
    # folds: sections with marked spots, ordered by their number of marked spots (largest first), are dealt to four folds
    # in serpentine order; a section without marked spots belongs to no fold and is used for fitting only
    section, g = meta['section'], meta['label'] == 1
    count = {s: int(g[section == s].sum()) for s in s4.SECTIONS}
    assert len(set(v for v in count.values() if v)) == sum(v > 0 for v in count.values()), 'tied counts need a tie rule'
    fold_of = {s: -1 for s in count}
    for i, s in enumerate(sorted([s for s in count if count[s] > 0], key=lambda s: -count[s])):
        q, j = divmod(i, 4)
        fold_of[s] = j if q % 2 == 0 else 3 - j
    meta['fold'] = np.array([fold_of[s] for s in section], dtype=np.int8)
    meta['gene_id'], meta['gene_symbol'] = genes
    np.savez_compressed(s4.PREP / 'metadata.npz', **meta)
    s4._cache.clear()
    info = {'spots': int(x.shape[0]), 'genes': int(x.shape[1]), 'marked_spots': int(g.sum()), 'unlabelled_spots': int((meta['label'] < 0).sum()),
            'border_spots': int(meta['border'].sum()), 'interior_spots': int((g & ~meta['border']).sum()),
            'sections': {s: {'accession': s4.SECTIONS[s], 'fold': fold_of[s], 'spots': int((section == s).sum()), 'marked': count[s],
                             'unlabelled': int(((meta['label'] < 0) & (section == s)).sum()), 'border': int(meta['border'][section == s].sum()),
                             'structure_sizes': sorted(np.bincount(meta['structure'][(section == s) & g]).tolist(), reverse=True) if count[s] else []} for s in s4.SECTIONS},
            'folds': [], 'units': []}
    for k in range(4):
        ix = s4.fold_rows(meta, k)
        tr = ix['training']
        pool_t, pool_o = tr[g[tr]], tr[~g[tr]]
        n_f = int(round(s4.N_CELLS * len(pool_t) / len(tr)))                 # marked spots in a sample at the fitted sections' own share
        by = lambda rows: {s: int(g[rows][section[rows] == s].sum()) for s in np.unique(section[rows])}
        info['folds'].append({'fold': k, 'sections': {q: sorted(set(section[v])) for q, v in ix.items()}, 'spots': {q: int(len(v)) for q, v in ix.items()},
                              'marked': {q: int(g[v].sum()) for q, v in ix.items()}, 'marked_by_section': {q: by(v) for q, v in ix.items()},
                              'share_natural': len(pool_t) / len(tr), 'marked_in_natural_sample': n_f})
        for r in range(3):
            rng = np.random.default_rng([20261205, 4, k, r])
            target = rng.permutation(pool_t)
            other = rng.permutation(pool_o)
            out = {'target': np.sort(target[:s4.N_TARGET]), 'other': np.sort(other[:s4.N_CELLS - s4.N_TARGET]),
                   'f_target': np.sort(target[:n_f]), 'f_other': np.sort(other[:s4.N_CELLS - n_f]),
                   'unseen_t': np.sort(target[n_f:]), 'unseen_o': np.sort(other[s4.N_CELLS - s4.N_TARGET:])}
            used = np.r_[out['f_target'], out['other']]
            assert n_f >= s4.N_TARGET and len(out['unseen_t']) >= s4.MIN_UNSEEN_TARGET and len(set(used)) == len(used)
            assert not set(out['unseen_t']) & set(used) and not set(out['unseen_o']) & set(used)
            assert len(out['target']) + len(out['other']) == len(out['f_target']) + len(out['f_other']) == s4.N_CELLS
            np.savez_compressed(s4.S4 / f'samples/{s4.unit_name(k, r)}.npz', **{q: meta['spot_id'][v] for q, v in out.items()})
            info['units'].append({'unit': s4.unit_name(k, r), **{q: int(len(v)) for q, v in out.items()}})
    fw.write_json(s4.S4 / 'PREPARE.json', info)
    print('spots %d genes %d | marked %d (%.2f%%) | border %d interior %d | unlabelled %d' % (
        info['spots'], info['genes'], info['marked_spots'], 100 * info['marked_spots'] / info['spots'], info['border_spots'], info['interior_spots'], info['unlabelled_spots']))
    for s, v in info['sections'].items():
        print('  %-10s fold %2d | spots %5d | marked %3d | border %3d | structures %s' % (s, v['fold'], v['spots'], v['marked'], v['border'], v['structure_sizes']))
    for f in info['folds']:
        print('fold %d | test %s | validation %s | spots %s | marked %s | natural share %.4f -> %d marked in 16,000' % (
            f['fold'], f['sections']['test'], f['sections']['validation'], f['spots'], f['marked'], f['share_natural'], f['marked_in_natural_sample']))
    u = info['units']
    print('unseen marked spots per unit: %d to %d | unseen other spots: %d to %d' % (
        min(q['unseen_t'] for q in u), max(q['unseen_t'] for q in u), min(q['unseen_o'] for q in u), max(q['unseen_o'] for q in u)))


if __name__ == '__main__':
    main()
