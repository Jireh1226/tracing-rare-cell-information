"""G, proteins as features, with protein levels standardized within donor.

The first pass used raw centred-log-ratio values; donor-level shifts in antibody signal made the
held-out R2 strongly negative in one fold. Here every protein is z-scored within each donor using that
donor's own cells (no labels), then readouts are fitted on fitting donors and scored on test donors.
A readout from 4,000 variable genes is the reference for what the RNA input offers at all.
"""
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common import OUT, WIDTH, fold, save, meta
from g_common import fit_readouts, excess
from g_hao import codes_for, slim


def within_donor(v, d):
    out = np.zeros_like(v, dtype=np.float64)
    for k in np.unique(d):
        m = d == k
        sd = v[m].std(0)
        out[m] = (v[m] - v[m].mean(0)) / np.where(sd > 0, sd, 1)
    return out


def main(folds):
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    adt = np.load(OUT / 'hao_adt_tcells.npz')
    names = adt['protein']
    pz = within_donor(adt['clr'].astype(np.float64), donors)
    for f in folds:
        ix, genes, xg, symbols = fold(f)
        sets = {'t': ix['training'], 'v': ix['validation'], 's': ix['test']}
        P = {k: pz[v] for k, v in sets.items()}
        is_g = labels[sets['t']] == 'gdT'
        auc = [float(roc_auc_score(is_g, P['t'][:, j])) for j in range(len(names))]
        xtr = xg[sets['t']]
        mean = np.asarray(xtr.mean(0)).ravel()
        var = np.asarray(xtr.multiply(xtr).mean(0)).ravel() - mean ** 2
        det = np.asarray((xtr > 0).mean(0)).ravel()
        hv = np.sort(np.argsort(-np.where(det >= .01, var, -1))[:4000])
        H = {k: xg[v][:, hv].toarray().astype(np.float64) for k, v in sets.items()}
        ro = fit_readouts(H['t'], P['t'], H['v'], P['v'], H['s'], P['s'], epochs=60, patience=6)
        rows = [{'fold': f, 'code': 'rna_4000_genes', 'condition': 'all', 'lin': slim(excess(ro['lin'], P['s'], WIDTH)),
                 'mlp': slim(excess(ro['nl'], P['s'], WIDTH, ro['nl_val'])), 'r2_lin': ro['lin'], 'r2_mlp': ro['nl'],
                 'proteins': names.tolist(), 'gdt_auc': auc}]
        print('G-protein', f, 'RNA reference S lin %.1f mlp %.1f ceiling %.1f' % (rows[0]['lin']['S'], rows[0]['mlp']['S'], rows[0]['mlp']['ceiling']), flush=True)
        del H
        for name, cond, w, b, relu in codes_for(f):
            z = {k: np.asarray(xg[v] @ w.T) for k, v in sets.items()}
            ro = fit_readouts(z['t'], P['t'], z['v'], P['v'], z['s'], P['s'], epochs=100, patience=8)
            rows.append({'fold': f, 'code': name, 'condition': cond, 'lin': slim(excess(ro['lin'], P['s'], WIDTH)),
                         'mlp': slim(excess(ro['nl'], P['s'], WIDTH, ro['nl_val'])), 'r2_lin': ro['lin'], 'r2_mlp': ro['nl']})
            top = np.argsort(-np.array(auc))[:3]
            print('G-protein', f, name, cond, 'S lin %.1f mlp %.1f ceiling %.1f excess %+.1f | top gdT proteins %s' % (
                rows[-1]['lin']['S'], rows[-1]['mlp']['S'], rows[-1]['mlp']['ceiling'], rows[-1]['mlp']['excess'],
                [(str(names[j]), round(auc[j], 2), round(float(ro['nl'][j]), 3)) for j in top]), flush=True)
            save(OUT / f'G_hao_protein_fold{f}.json', rows)
    print('G_PROTEIN_DONE', folds, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2, 3])
