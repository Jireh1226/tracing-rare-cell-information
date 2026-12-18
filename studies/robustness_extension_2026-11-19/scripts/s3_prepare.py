"""Step 3 preparation. Donor plan from labels only, then expression matrices for the donor blocks.

See step3_cohort/PROTOCOL_STEP3.md. Reads the downloaded files read-only; run with `python -I -B`.
Usage: s3_prepare.py plan      labels and counts only: eligibility, donor order, blocks, feasibility
       s3_prepare.py matrices  raw counts for the planned donors, duplicate check against Hao, log1p CPM per block
No model is fitted and no held-out quantity is computed here.
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import sparse

ROOT = Path('/work/rare-cell-study')
HERE = ROOT / 'robustness_extension_2026-11-19/step3_cohort'
FILES = {'cd8': HERE / 'data_raw/hiha_cd8/hiha_cd8_gdT_MAIT.h5ad', 'cd4': HERE / 'data_raw/hiha_cd4/hiha_cd4.h5ad'}
EXPECTED_BYTES = {'cd8': 3141679623, 'cd4': 5627202419}
HAO = ROOT / 'reproduction_20261118/output/hao'
MARKERS = ['TRGV9', 'TRDV2', 'TRDC', 'SLC4A10', 'TRAV1-2', 'LTK']
SALT = 'rare-cells-step3|'
N_FULL, N_TARGET, BLOCKS = 28000, 140, 8


def column(group, name):
    c = group[name]
    if isinstance(c, h5py.Group) and 'categories' in c:
        return c['categories'][:].astype(str)[c['codes'][:]]
    return c[:].astype(str) if c.dtype.kind in 'OSU' else c[:]


def read_obs():
    out = {}
    for tag, path in FILES.items():
        assert path.stat().st_size == EXPECTED_BYTES[tag], (tag, path.stat().st_size)
        with h5py.File(path, 'r') as f:
            obs = f['obs']
            cols = {k: column(obs, k) for k in ['donor_id', 'AIFI_L1', 'AIFI_L2', 'AIFI_L3', 'subject.ageGroup', 'subject.cmv', 'cohort.cohortGuid', 'assay', 'disease', 'sex']}
            cols['cell_id'] = column(obs, obs.attrs['_index'])
            cols['file'] = np.full(len(cols['cell_id']), tag)
            cols['row'] = np.arange(len(cols['cell_id']))
        for k, v in cols.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def plan():
    o = read_obs()
    assert len(set(o['cell_id'])) == len(o['cell_id'])
    assert set(o['AIFI_L1']) == {'T cell'} and set(o['assay']) == {"10x 3' v3"}
    donors = np.unique(o['donor_id'])
    table = {}
    for d in donors:
        k = o['donor_id'] == d
        groups = np.unique(o['subject.ageGroup'][k])
        assert len(groups) == 1
        table[d] = {'t_cells': int(k.sum()), 'gdT': int(np.sum(o['AIFI_L2'][k] == 'gdT')), 'MAIT': int(np.sum(o['AIFI_L2'][k] == 'MAIT')),
                    'age_group': str(groups[0]), 'cmv': str(np.unique(o['subject.cmv'][k])[0]), 'cohort': str(np.unique(o['cohort.cohortGuid'][k])[0]),
                    'order_key': hashlib.sha256((SALT + d).encode()).hexdigest()}
        table[d]['eligible'] = table[d]['age_group'] != 'Children' and table[d]['gdT'] >= 100 and table[d]['t_cells'] >= 8000
    order = sorted([d for d in donors if table[d]['eligible']], key=lambda d: table[d]['order_key'])
    blocks, skipped, i = [], [], 0
    while len(blocks) < BLOCKS and i + 8 <= len(order):
        group = order[i:i + 8]
        fit = group[:4]
        tgt = sum(table[d]['gdT'] for d in fit)
        oth = sum(table[d]['t_cells'] - table[d]['gdT'] for d in fit)
        entry = {'donors': group, 'fitting': fit, 'validation': group[4:6], 'test': group[6:8], 'fitting_target_cells': tgt, 'fitting_other_cells': oth,
                 'feasible': tgt >= N_TARGET and oth >= N_FULL - N_TARGET}
        (blocks if entry['feasible'] else skipped).append(entry)
        i += 8
    out = {'cells': int(len(o['cell_id'])), 'donors': int(len(donors)), 'labels_L2': {k: int(v) for k, v in zip(*np.unique(o['AIFI_L2'], return_counts=True))},
           'gdT_L3': {k: int(v) for k, v in zip(*np.unique(o['AIFI_L3'][o['AIFI_L2'] == 'gdT'], return_counts=True))},
           'eligible_donors': len(order), 'adults': int(sum(v['age_group'] != 'Children' for v in table.values())),
           'adults_with_100_gdT': int(sum(v['age_group'] != 'Children' and v['gdT'] >= 100 for v in table.values())),
           'eligibility_rule': 'adult, at least 100 gdT cells, at least 8,000 T cells', 'order_rule': 'ascending sha256 of "%s" + donor_id' % SALT,
           'blocks': blocks, 'skipped_groups': skipped, 'donor_table': table}
    assert len(order) >= 40, 'fewer than 40 eligible donors: cohort insufficient under the protocol'
    assert len(blocks) == BLOCKS, 'could not form eight feasible blocks'
    used = [d for b in blocks for d in b['donors']]
    assert len(set(used)) == 64
    (HERE / 'DONOR_PLAN.json').write_text(json.dumps(out, indent=1) + '\n')
    print('cells', out['cells'], 'donors', out['donors'], 'adults', out['adults'], 'adults with >=100 gdT', out['adults_with_100_gdT'], 'eligible', len(order), 'skipped groups', len(skipped))
    print('L2 labels', out['labels_L2'])
    for b, e in enumerate(blocks):
        print('block', b, 'fit', e['fitting'], [table[d]['gdT'] for d in e['fitting']], 'val', [table[d]['gdT'] for d in e['validation']], 'test', [table[d]['gdT'] for d in e['test']],
              '| fit target', e['fitting_target_cells'], 'other', e['fitting_other_cells'])


def load_counts(path, rows):
    """Rows of raw/X (CSR) as an integer-valued float32 CSR matrix."""
    with h5py.File(path, 'r') as f:
        x = f['raw/X']
        assert x.attrs['encoding-type'] == 'csr_matrix'
        shape = tuple(int(v) for v in x.attrs['shape'])
        indptr = x['indptr'][:]
        data, indices = x['data'][:], x['indices'][:].astype(np.int32)
        var = f['raw/var']
        gene_id = column(var, var.attrs['_index'])
        symbol = column(var, 'gene_symbols')            # the 10x reference names, the naming Hao's files use
        feature_name = column(var, 'feature_name')      # CELLxGENE's updated names
    m = sparse.csr_matrix((data, indices, indptr), shape=shape)[rows]
    del data, indices
    return m, gene_id, symbol, feature_name


def matrices():
    planned = json.loads((HERE / 'DONOR_PLAN.json').read_text())
    o = read_obs()
    used = {d: (b, role) for b, e in enumerate(planned['blocks']) for role in ['fitting', 'validation', 'test'] for d in e[role]}
    keep = np.flatnonzero(np.isin(o['donor_id'], list(used)))
    parts, genes = [], None
    for tag, path in FILES.items():
        sel = keep[o['file'][keep] == tag]
        m, gene_id, symbol, feature_name = load_counts(path, o['row'][sel])
        if genes is None:
            genes = (gene_id, symbol, feature_name)
        assert np.array_equal(genes[0], gene_id)
        assert np.all(m.data == np.floor(m.data)) and m.data.min() >= 1
        parts.append((sel, m))
        print('loaded', tag, m.shape, 'nnz', m.nnz, flush=True)
    order = np.concatenate([p[0] for p in parts])
    x = sparse.vstack([p[1] for p in parts]).tocsr()
    del parts
    gene_id, symbol, feature_name = genes
    assert len(set(symbol)) == len(symbol)
    for s in MARKERS:
        assert np.sum(symbol == s) == 1 and np.sum(feature_name == s) == 1, s
        assert np.flatnonzero(symbol == s)[0] == np.flatnonzero(feature_name == s)[0], s
    # duplicate check against Hao T cells: identical raw count vectors over shared genes (two integer signatures)
    hm = np.load(HAO / 'metadata.npz')
    hx = sparse.load_npz(HAO / 'raw_tcells.npz').tocsr()
    # Hao's files carry 10x gene names only (its gene_id column holds names), so genes are matched by 10x name.
    shared = np.intersect1d(symbol, hm['gene_symbol'])
    assert len(shared) >= 20000, 'gene overlap with Hao too small for a meaningful duplicate check: %d' % len(shared)
    pos_new = {g: i for i, g in enumerate(symbol)}
    pos_hao = {g: i for i, g in enumerate(hm['gene_symbol'])}
    rng = np.random.default_rng(20261119)
    sig = []
    for _ in range(2):
        r = rng.integers(1, 2 ** 20, size=len(shared)).astype(np.int64)
        rn, rh = np.zeros(len(gene_id), np.int64), np.zeros(hx.shape[1], np.int64)
        rn[[pos_new[g] for g in shared]] = r
        rh[[pos_hao[g] for g in shared]] = r
        sig.append((x.astype(np.int64) @ rn, hx.astype(np.int64) @ rh))
    assert not np.any(sig[0][0] == 0) and not np.any(sig[0][1] == 0), 'a cell has no counts on the shared genes'
    new_keys = {}
    for i, key in enumerate(zip(sig[0][0].tolist(), sig[1][0].tolist())):
        new_keys.setdefault(key, []).append(i)
    cn, ch = np.array([pos_new[g] for g in shared]), np.array([pos_hao[g] for g in shared])
    candidates, duplicates = 0, 0
    for j, key in enumerate(zip(sig[0][1].tolist(), sig[1][1].tolist())):
        for i in new_keys.get(key, []):         # equal signatures are confirmed on the full vectors
            candidates += 1
            duplicates += int(np.array_equal(np.asarray(x[i][:, cn].todense()), np.asarray(hx[j][:, ch].todense())))
    print('duplicate check: shared genes', len(shared), 'signature matches', candidates, 'identical vectors', duplicates, flush=True)
    assert duplicates == 0, 'cells with count vectors identical to Hao cells: %d' % duplicates
    totals = np.asarray(x.sum(1)).ravel()
    assert (totals > 0).all()
    xl = x.multiply((1e6 / totals)[:, None]).tocsr().astype(np.float32)
    xl.data = np.log1p(xl.data)
    (HERE / 'blocks').mkdir(exist_ok=True)
    audit = {'cells': int(x.shape[0]), 'genes': int(x.shape[1]), 'nnz': int(x.nnz), 'shared_genes_with_hao': int(len(shared)), 'signature_matches_with_hao': candidates, 'duplicate_cells_with_hao': duplicates,
             'normalization': 'log1p(raw / all-gene cell total * 1e6)', 'blocks': []}
    donor, block_of = o['donor_id'][order], np.array([used[d][0] for d in o['donor_id'][order]])
    role = np.array([used[d][1] for d in donor])
    for b in range(len(planned['blocks'])):
        k = np.flatnonzero(block_of == b)
        xb = xl[k]
        fit = role[k] == 'fitting'
        genes_kept = np.flatnonzero(np.asarray((xb[fit] > 0).sum(0)).ravel() >= 3)
        sparse.save_npz(HERE / f'blocks/block{b}_log.npz', xb, compressed=True)
        np.savez_compressed(HERE / f'blocks/block{b}_meta.npz', cell_id=o['cell_id'][order][k], donor=donor[k], role=role[k], label_l2=o['AIFI_L2'][order][k],
                            label_l3=o['AIFI_L3'][order][k], total_counts=totals[k], genes_kept=genes_kept, gene_id=gene_id, gene_symbol=symbol, feature_name=feature_name)
        lab = o['AIFI_L2'][order][k]
        rec = {'block': b, 'cells': int(len(k)), 'genes_kept': int(len(genes_kept)), 'cells_by_role': {r: int(np.sum(role[k] == r)) for r in ['fitting', 'validation', 'test']},
               'gdT_by_role': {r: int(np.sum((role[k] == r) & (lab == 'gdT'))) for r in ['fitting', 'validation', 'test']},
               'test_prevalence': float(np.mean(lab[role[k] == 'test'] == 'gdT')),
               'marker_detection_in_fitting_gdT': {s: float((xb[fit & (lab == 'gdT')][:, int(np.flatnonzero(symbol == s)[0])] > 0).mean()) for s in MARKERS[:3]},
               'marker_detection_in_fitting_other': {s: float((xb[fit & (lab != 'gdT')][:, int(np.flatnonzero(symbol == s)[0])] > 0).mean()) for s in MARKERS[:3]}}
        audit['blocks'].append(rec)
        print(rec, flush=True)
    (HERE / 'DATA_AUDIT.json').write_text(json.dumps(audit, indent=1) + '\n')
    print('S3_PREPARE_DONE duplicates', duplicates)


if __name__ == '__main__':
    {'plan': plan, 'matrices': matrices}[sys.argv[1]]()
