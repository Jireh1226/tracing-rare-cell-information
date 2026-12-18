"""Read-only counterexample checks on archived Hao rarity fits (2026-12-13). CPU only. No training on cohort data.
Run from the project root: CUDA_VISIBLE_DEVICES=-1 .venv/bin/python counterexample_checks_2026-12-13/counter_checks.py
Writes counter_results.json next to this script. Inputs are opened read-only.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '4'
from pathlib import Path
import json, time
import numpy as np
from scipy import sparse
import torch
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AUC

out = Path(__file__).resolve().parent
root = Path('reproduction_20261118/output/hao')
t0 = time.time()
with np.load(root / 'metadata.npz') as o:
    meta = dict(o)
x = sparse.load_npz(root / 'log_tcells.npz').tocsr()
ci = {c: i for i, c in enumerate(meta['cell_id'])}
gi = {g: i for i, g in enumerate(meta['gene_id'])}
labels = meta['celltype.l2']
donors = meta['donor']
arms = ['high', 'low', 'weighted']
res = dict(folds=[])
rng = np.random.default_rng(20261213)


def stats(a):
    a = np.asarray(a, float)
    return dict(mean=float(a.mean()), sd=float(a.std()), n=int(a.size))


for fold in range(4):
    folder = root / 'rarity_mechanism' / f'fold{fold}'
    cf = root / 'cell_tracking' / f'fold{fold}'
    with np.load(folder / 'split.npz') as o:
        split = dict(o)
    with np.load(cf / 'identities.npz') as o:
        ids = dict(o)
    genes = np.array([gi[i] for i in split['genes']])
    sym = meta['gene_symbol'][genes]
    g = len(genes)
    train = np.array([ci[i] for i in split['training_cells']])
    test = np.array([ci[i] for i in split['test_cells']])
    assert not set(donors[train]) & set(donors[test])
    ix = np.r_[train, test]
    ntr = len(train)
    pos = {c: k for k, c in enumerate(meta['cell_id'][ix])}
    xx = x[ix][:, genes].astype(np.float64).tocsr()
    lab = labels[ix]
    don = donors[ix]
    istest = np.arange(len(ix)) >= ntr
    y = lab == 'gdT'
    panel = ids['gdT_markers']
    assert list(sym[panel]) == ['TRGV9', 'TRDV2', 'TRDC'], sym[panel]
    j = int(panel[2])
    mait = ids['MAIT_markers'] if 'MAIT_markers' in ids else None
    ctrl = ids['gdT_matched']
    xj = xx[:, j].toarray().ravel()
    xpanel = xx[:, panel].toarray()

    # ---- load models ----
    models = {}
    for seed in range(3):
        for c in arms:
            p = torch.load(folder / f'relu_{seed}_{c}' / 'selected.pt', weights_only=True, map_location='cpu')
            models[('relu', seed, c)] = (p['W'].numpy().astype(float), p['b'].numpy().astype(float), None)
    for c in arms:
        p = torch.load(folder / f'linear_0_{c}' / 'selected.pt', weights_only=True, map_location='cpu')
        models[('linear', 0, c)] = (p['W'].numpy().astype(float), p['b'].numpy().astype(float), None)
        with np.load(folder / f'linear_0_{c}' / 'pca_reference.npz') as o:
            comp, mu = o['components'].astype(float), o['mean'].astype(float)
        models[('pca', 0, c)] = (comp, mu - comp.T @ (comp @ mu), mu)
    keys = list(models)
    Wall = np.concatenate([models[k][0] for k in keys], axis=0)  # (50*K, g)
    Z = np.asarray(xx @ Wall.T)  # cells x 50K
    zof = {k: Z[:, 50 * n:50 * (n + 1)] for n, k in enumerate(keys)}
    Q = {k: np.linalg.qr(models[k][0].T)[0] for k in keys}  # g x 50 orthonormal row-space basis

    # ---- contrasts in expression space, fitting cells only ----
    def mean_of(mask):
        return np.asarray(xx[mask].mean(axis=0)).ravel()
    trm = ~istest
    mu_T = mean_of(trm & y)
    contrasts = {}
    for name in ['CD8 TEM', 'MAIT', 'CD4 CTL', 'CD8 TCM']:
        contrasts[name] = mean_of(trm & (lab == name))
    contrasts['all other T'] = mean_of(trm & ~y)
    sub = rng.choice(np.flatnonzero(istest), 2000, replace=False)
    Xsub = xx[sub].toarray()
    gd_sub = y[sub]

    frec = dict(fold=fold, genes=g, mean_leverage=50 / g, fits=[], neighbors={}, mlp={})
    for k in keys:
        arch, seed, c = k
        W, b, pmu = models[k]
        q = Q[k]
        z = zof[k]
        lev = np.sum(q ** 2, axis=1)
        r = dict(arch=arch, seed=seed, condition=c)
        # C1/C9: leverage, percentile, block fraction, baselines
        r['marker_leverage'] = lev[panel].tolist()
        r['marker_leverage_percentile'] = [float((lev < lev[m]).mean()) for m in panel]
        r['control_leverage'] = lev[ctrl].tolist()
        if mait is not None:
            r['mait_marker_leverage'] = lev[mait].tolist()
        r['median_leverage'] = float(np.median(lev))
        # C1/C5: retained fraction of each contrast and held-out gap
        r['contrast'] = {}
        for name, mu_C in contrasts.items():
            d = mu_T - mu_C
            pd_ = q @ (q.T @ d)
            comp_mask = (~y) if name == 'all other T' else (lab == name)
            s = (np.asarray(xx @ pd_).ravel() - mu_C @ pd_) / (d @ d)
            s_raw = (np.asarray(xx @ d).ravel() - mu_C @ d) / (d @ d)
            gaps, gaps_raw = [], []
            for dn in np.unique(don[istest]):
                a = istest & (don == dn) & y
                bb = istest & (don == dn) & comp_mask
                gaps.append(float(s[a].mean() - s[bb].mean()))
                gaps_raw.append(float(s_raw[a].mean() - s_raw[bb].mean()))
            r['contrast'][name] = dict(retained=float(pd_ @ pd_ / (d @ d)), test_gap=gaps, raw_gap=gaps_raw)
        # marker block fraction for test gdT cells (relative to CD8 TEM mean, as in the report)
        vm = xpanel - contrasts['CD8 TEM'][panel]
        frac = np.sum((vm @ q[panel]) ** 2, axis=1) / np.sum(vm ** 2, axis=1)
        r['marker_fraction_test_gdT'] = float(frac[istest & y].mean())
        # C4: invariant Fisher readout fitted on all fitting cells, scored on test donors
        def fisher(tr_mask, te_mask, pos_lab):
            zt, yt = z[tr_mask], pos_lab[tr_mask]
            m1, m0 = zt[yt].mean(0), zt[~yt].mean(0)
            sw = (np.cov(zt[yt].T) * (yt.sum() - 1) + np.cov(zt[~yt].T) * ((~yt).sum() - 1)) / (len(yt) - 2)
            sw = sw + 1e-8 * np.trace(sw) / 50 * np.eye(50)
            a = np.linalg.solve(sw, m1 - m0)
            sc = z @ a
            outd = {}
            for dn in np.unique(don[istest]):
                m = te_mask & (don == dn)
                yy = pos_lab[m]
                s1, s0 = sc[m][yy], sc[m][~yy]
                pooled = ((len(s1) - 1) * s1.var(ddof=1) + (len(s0) - 1) * s0.var(ddof=1)) / (len(s1) + len(s0) - 2)
                outd[str(dn)] = dict(ap=float(AP(yy, sc[m])), auc=float(AUC(yy, sc[m])), d2=float((s1.mean() - s0.mean()) ** 2 / pooled))
            return outd
        r['fisher_all'] = fisher(trm, istest, y)
        two = np.isin(lab, ['gdT', 'CD8 TEM'])
        r['fisher_cd8tem'] = fisher(trm & two, istest & two, y)
        # C2/C3: TRDC gate, fitted vs unseen vs test, centred decomposition
        v = W[:, j]
        pre = z @ v + b[j]
        if arch != 'pca':
            samp = np.load(folder / f'sample_{seed}_{c}.npz')
            srow = np.array([pos[s] for s in samp['cell_id']])
            assert (srow < ntr).all()
            insample = np.zeros(len(ix), bool)
            insample[srow] = True
            mu = np.asarray(xx[srow].mean(axis=0)).ravel()
            const = float(b[j] + (W @ mu) @ v)
            ownc = (xj - mu[j]) * (v @ v)
            otherc = pre - const - ownc
            own0 = xj * (v @ v)
            groups = dict(fitted=trm & insample & y & (xj > 0), unseen_fit_donor=trm & ~insample & y & (xj > 0),
                          test=istest & y & (xj > 0), test_cd8tem_pos=istest & (lab == 'CD8 TEM') & (xj > 0),
                          fitted_nontarget_pos=trm & insample & ~y & (xj > 0))
            gate = {}
            for name, m in groups.items():
                if m.sum() == 0:
                    continue
                o = np.maximum(pre[m], 0) if arch == 'relu' else pre[m]
                gate[name] = dict(n=int(m.sum()), zero=float((pre[m] <= 0).mean()), mse=float(((o - xj[m]) ** 2).mean()),
                                  x_mean=float(xj[m].mean()), pre_mean=float(pre[m].mean()), pre_sd=float(pre[m].std()),
                                  own_raw=float(own0[m].mean()), other_raw=float((pre[m] - b[j] - own0[m]).mean()),
                                  own_centred=float(ownc[m].mean()), other_centred_mean=float(otherc[m].mean()),
                                  other_centred_sd=float(otherc[m].std()),
                                  closed_if_no_cell_specific_other=float(((const + ownc[m]) <= 0).mean()),
                                  closed_if_no_constant=float(((b[j] + ownc[m] + otherc[m] + mu[j] * (v @ v)) <= 0).mean()))
            r['trdc'] = dict(norm=float(np.linalg.norm(v)), bias=float(b[j]), constant_offset=const, gate=gate,
                             all_test_open=float((pre[istest] > 0).mean()), all_fit_sample_open=float((pre[srow] > 0).mean()))
            # top genes behind the constant and the cell-specific term (test gdT with TRDC>0)
            gram = W.T @ v
            cvec = gram * mu
            cvec[j] = 0
            m = groups['test']
            dvec = gram * (np.asarray(xx[m].mean(axis=0)).ravel() - mu)
            dvec[j] = 0
            def top(vec):
                o = np.argsort(vec)
                return dict(neg=[(str(sym[i]), float(vec[i])) for i in o[:8]], pos=[(str(sym[i]), float(vec[i])) for i in o[::-1][:8]])
            r['trdc']['constant_by_gene'] = top(cvec)
            r['trdc']['test_specific_by_gene'] = top(dvec)
            r['trdc']['constant_sum_other_genes'] = float(cvec.sum())
            # per-neuron constant: which latent coordinate carries the offset
            zmean, zsd = z[srow].mean(0), z[srow].std(0)
            con = zmean * v
            kk = int(np.argmax(abs(con)))
            r['trdc']['largest_constant_neuron'] = dict(index=kk + 1, mean_activation=float(zmean[kk]), sd_activation=float(zsd[kk]),
                                                        constant_contribution=float(con[kk]), sd_contribution=float(zsd[kk] * abs(v[kk])),
                                                        share_of_abs_constant=float(abs(con[kk]) / abs(con).sum()))
        # C7: held-out reconstruction and gate statistics on 2,000 test cells
        zs = z[sub]
        if arch == 'pca':
            rec = pmu + (zs - pmu @ W.T) @ W
        else:
            rec = zs @ W + b
        if arch == 'relu':
            presub = rec
            rec = np.maximum(rec, 0)
            zero = Xsub == 0
            r['relu_gate'] = dict(closed_when_absent=float((presub[zero] <= 0).mean()), closed_when_present=float((presub[~zero] <= 0).mean()),
                                  negative_bias_fraction=float((b < 0).mean()), dead_units=int((presub.max(0) <= 0).sum()),
                                  dead_units_expressed=int(((presub.max(0) <= 0) & (Xsub.max(0) > 0)).sum()))
        err = (rec - Xsub) ** 2
        r['test_mse_all_genes'] = float(err.mean())
        r['test_mse_all_genes_gdT'] = float(err[gd_sub].mean())
        r['test_mse_panel_gdT'] = float(err[gd_sub][:, panel].mean())
        frec['fits'].append(r)
    # ---- C7: principal angles (cos^2 summed / 50 = shared fraction of the 50-dim subspace) ----
    def shared(a, bkey):
        s = np.linalg.svd(Q[a].T @ Q[bkey], compute_uv=False)
        return float(np.sum(s ** 2) / 50)
    ang = {}
    for c in arms:
        ang[c] = dict(relu_vs_pca=[shared(('relu', s, c), ('pca', 0, c)) for s in range(3)],
                      linear_vs_pca=shared(('linear', 0, c), ('pca', 0, c)),
                      relu_seed_pairs=[shared(('relu', a, c), ('relu', b2, c)) for a, b2 in [(0, 1), (0, 2), (1, 2)]])
    ang['relu_high_vs_low_same_seed'] = [shared(('relu', s, 'high'), ('relu', s, 'low')) for s in range(3)]
    ang['relu_low_vs_weighted_same_seed'] = [shared(('relu', s, 'low'), ('relu', s, 'weighted')) for s in range(3)]
    ang['pca_high_vs_low'] = shared(('pca', 0, 'high'), ('pca', 0, 'low'))
    ang['pca_low_vs_weighted'] = shared(('pca', 0, 'low'), ('pca', 0, 'weighted'))
    frec['shared_subspace'] = ang
    # ---- C6: neighbour overlap between seeds within a condition versus between conditions ----
    qg = ids['query_label'] == 'gdT'
    nn = {}
    for seed in range(3):
        for c in arms:
            with np.load(cf / f'relu_{seed}_{c}' / 'neighbors_original.npz') as o:
                nn[(seed, c)] = o['indices'][qg, :15]
    def ov(a, bb):
        return float((nn[a][:, :, None] == nn[bb][:, None, :]).any(axis=2).sum(axis=1).mean())
    frec['neighbors'] = dict(
        same_condition_other_seed={c: [ov((a, c), (b2, c)) for a, b2 in [(0, 1), (0, 2), (1, 2)]] for c in arms},
        same_seed_high_low=[ov((s, 'high'), (s, 'low')) for s in range(3)],
        other_seed_high_low=[ov((a, 'high'), (b2, 'low')) for a, b2 in [(0, 1), (1, 2), (2, 0)]],
        same_seed_low_weighted=[ov((s, 'low'), (s, 'weighted')) for s in range(3)])
    # ---- readout families from archived predictions ----
    for arch, seeds in [('relu', range(3)), ('linear', [0])]:
        for fam in ['logistic', 'MLP']:
            for c in arms:
                vals = {}
                for seed in seeds:
                    with np.load(folder / f'{arch}_{seed}_{c}' / f'predictions_gdT_{fam}.npz') as o:
                        for dn in np.unique(o['donor']):
                            m = o['donor'] == dn
                            vals.setdefault(str(dn), []).append(float(AP(o['y'][m], o['p'].ravel()[m])))
                frec['mlp'][f'{arch}_{fam}_{c}'] = {d: float(np.mean(a)) for d, a in vals.items()}
    res['folds'].append(frec)
    print('fold', fold, 'done', round(time.time() - t0), 's', flush=True)

(out / 'counter_results.json').write_text(json.dumps(res, indent=1) + '\n')
print('written', round(time.time() - t0), 's')
