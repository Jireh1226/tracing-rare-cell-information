"""Stage 2 preparation (SPEC.md section 6). Protein gate, nested training samples, unseen cells. CPU only, no fitting.

The gate uses antibody values only. Published labels are used to stratify the background sample and, in the printed
summary, to describe the gated cells. No expression value and no outcome is read to set a threshold.
Usage: s2_prepare.py        writes stage2/labels_protein.npz, stage2/samples/*.npz and stage2/PREPARE.json
"""
import numpy as np
from scipy.stats import gaussian_kde

import fw
from common import meta, DATA, RAR, OUT as REVIEW_OUT, _cache
from f_weighted_large import draw

DEST = fw.HERE / 'stage2'
TARGETS = ['Vd2', 'MAIT']
MARGIN = 0.25
# antibody, window of the centred log-ratio value in which the density minimum is taken
GATES = {'vd2': ('TCR-V-2', 0.5, 2.75), 'va72': ('TCR-V-7.2', -0.75, 1.25), 'cd161': ('CD161', -0.5, 1.5)}
TARGET_SETS = [500, 280, 140, 50]                                   # each drawn inside the previous one
OTHER_SETS = [27950, 27860, 27720, 27500, 9950, 9500, 2660]         # each drawn inside the previous one


def valley(v, lo, hi, bw=.15):
    grid = np.linspace(lo, hi, 201)
    dens = gaussian_kde(v, bw_method=bw / v.std())(grid)
    return float(grid[np.argmin(dens)])


def gate():
    m = meta()
    z = np.load(REVIEW_OUT / 'hao_adt_tcells.npz')
    col = {p: i for i, p in enumerate(z['protein'])}
    clr, don = z['clr'], m['donor']
    assert len(clr) == len(don)
    if 'cell_id' in z.files:
        assert np.array_equal(z['cell_id'], m['cell_id'])
    donors = np.unique(don)

    def thresholds(name, mask=None):
        p, lo, hi = GATES[name]
        thr = np.zeros(len(don))
        per = []
        for d in donors:
            k = (don == d) if mask is None else (don == d) & mask
            t = valley(clr[k, col[p]].astype(np.float64), lo, hi)
            thr[don == d] = t
            per.append(t)
        return clr[:, col[p]].astype(np.float64), thr, per
    v2, t2, p2 = thresholds('vd2')
    va, ta, pa = thresholds('va72')
    vc, tc, pc = thresholds('cd161', mask=va > ta)
    vd2, mait = v2 > t2, (va > ta) & (vc > tc)
    near_vd2 = np.abs(v2 - t2) < MARGIN
    near_mait = ((np.abs(va - ta) < MARGIN) & (vc > tc - MARGIN)) | ((np.abs(vc - tc) < MARGIN) & (va > ta - MARGIN))
    assert not np.any(vd2 & mait)
    np.savez_compressed(DEST / 'labels_protein.npz', cell_id=m['cell_id'], Vd2=vd2, MAIT=mait, near_Vd2=near_vd2, near_MAIT=near_mait,
                        donors=donors, threshold_vd2=np.array(p2), threshold_va72=np.array(pa), threshold_cd161=np.array(pc))
    info = {'gates': {k: {'antibody': v[0], 'window': [v[1], v[2]], 'bandwidth': .15} for k, v in GATES.items()}, 'margin_for_K3': MARGIN,
            'donors': donors.tolist(), 'threshold_vd2': p2, 'threshold_va72': pa, 'threshold_cd161_among_va72_positive': pc}
    for name, g, near, pub in [('Vd2', vd2, near_vd2, 'gdT'), ('MAIT', mait, near_mait, 'MAIT')]:
        info[name] = {'cells': int(g.sum()), 'by_donor': [int(g[don == d].sum()) for d in donors], 'near_threshold_cells': int(near.sum()),
                      'near_threshold_gated_cells': int((near & g).sum()), 'published_label_share_among_gated': float(np.mean(m['celltype.l2'][g] == pub))}
    return {'Vd2': vd2, 'MAIT': mait}, info


def main():
    (DEST / 'samples').mkdir(parents=True, exist_ok=True)
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    gates, info = gate()
    strata = np.char.add(np.char.add(donors.astype(str), '|'), labels.astype(str))
    info['units'] = []
    for f in range(4):
        sp = np.load(RAR / f'fold{f}/split.npz')
        ix = {k.replace('_cells', ''): np.array([_cache['ci'][c] for c in sp[k]]) for k in ['training_cells', 'validation_cells', 'test_cells']}
        rep = np.array([_cache['ci'][c] for c in np.load(DATA / f'readouts_fold{f}/split_seed0.npz')['representation_cells']])
        assert np.all(np.isin(rep, ix['training']))
        for ti, target in enumerate(TARGETS):
            g = gates[target]
            for r in range(3):
                rng = np.random.default_rng([20261204, f, r, ti])
                out, cur = {}, rep[g[rep]]
                for n in TARGET_SETS:
                    cur = draw(cur, donors, n, rng)
                    out[f't{n}'] = np.sort(cur)
                cur = rep[~g[rep]]
                for n in OTHER_SETS:
                    cur = draw(cur, strata, n, rng)
                    out[f'o{n}'] = np.sort(cur)
                for a, b in zip(TARGET_SETS[:-1], TARGET_SETS[1:]):
                    assert set(out[f't{b}']) <= set(out[f't{a}'])
                for a, b in zip(OTHER_SETS[:-1], OTHER_SETS[1:]):
                    assert set(out[f'o{b}']) <= set(out[f'o{a}'])
                used = np.r_[out['t500'], out['o27950']]
                free = np.setdiff1d(ix['training'], used)
                out['unseen_t'] = np.sort(free[g[free]])
                free_o = rng.permutation(free[~g[free]])
                out['unseen_o'] = np.sort(free_o[:20000])
                # K1: 140 random background cells of the 28,000-cell sample, and 140 random unseen background cells for comparison
                out['fake140'] = np.sort(rng.permutation(out['o27860'])[:140])
                out['unseen_fake140'] = np.sort(rng.permutation(out['unseen_o'])[:140])
                assert len(set(used)) == len(used) and not set(out['unseen_t']) & set(used) and not set(out['unseen_o']) & set(used)
                np.savez_compressed(DEST / f'samples/{target}_fold{f}_draw{r}.npz', **{k: m['cell_id'][v] for k, v in out.items()})
                info['units'].append({'target': target, 'fold': f, 'draw': r, 'pool_cells': int(len(rep)), 'pool_target': int(g[rep].sum()),
                                      'pool_other': int((~g[rep]).sum()), 'training_cells': int(len(ix['training'])), 'training_target': int(g[ix['training']].sum()),
                                      'unseen_target': int(len(out['unseen_t'])), 'unseen_other_available': int(len(free_o)), 'unseen_other_used': int(len(out['unseen_o'])),
                                      'validation_target': int(g[ix['validation']].sum()), 'validation_cells': int(len(ix['validation'])),
                                      'test_target': int(g[ix['test']].sum()), 'test_cells': int(len(ix['test'])),
                                      'test_target_by_donor': {str(d): int((g[ix['test']] & (donors[ix['test']] == d)).sum()) for d in np.unique(donors[ix['test']])},
                                      'target_cells_by_donor_t140': {str(d): int((donors[out['t140']] == d).sum()) for d in np.unique(donors[rep])}})
                u = info['units'][-1]
                print('%-4s fold %d draw %d | pool %d target %d other %d | unseen target %d other %d | validation target %d | test target %d of %d' % (
                    target, f, r, u['pool_cells'], u['pool_target'], u['pool_other'], u['unseen_target'], u['unseen_other_available'], u['validation_target'], u['test_target'], u['test_cells']), flush=True)
    fw.write_json(DEST / 'PREPARE.json', info)
    for k in ['Vd2', 'MAIT']:
        print(k, info[k])
    print('thresholds', {k: np.round(info[k], 2).tolist() for k in ['threshold_vd2', 'threshold_va72', 'threshold_cd161_among_va72_positive']})


if __name__ == '__main__':
    main()
