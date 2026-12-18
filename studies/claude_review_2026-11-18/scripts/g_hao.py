"""G on the Hao models: trained readouts, separate from the tied decoder, at four feature levels.

markers   TRGV9, TRDV2, TRDC from the code, with and without the marker's own contribution to the code
genes     all genes with each model's own decoder (variance certificate); 4,000 variable genes with readouts
programs  NMF programs fitted on fitting donors (K = 100 and 200), projected on held-out cells
proteins  228 surface proteins measured on the same cells and never shown to the models
Codes: exact PCA, the study's selected ReLU and linear models, the ReLU model trained from PCA (seed 0).
Readouts are fitted on fitting donors, selected on validation donors, scored on test donors.
"""
import sys
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from common import (OUT, CONDS, GDT, WIDTH, fold, state, unit, marker_index, save, meta)
from g_common import (ceiling_eigs, fit_readouts, excess, train_tied, decode, r2_test, nmf_fit, nmf_project, _t, dev)


def codes_for(f):
    out = []
    for cond in CONDS:
        p = np.load(OUT / f'pca/fold{f}_s0_{cond}.npz')
        w, mu = p['components'].astype(np.float64), p['mean'].astype(np.float64)
        out.append(('pca', cond, w, mu - w.T @ (w @ mu), False))
        out.append(('relu_selected', cond, *state(unit(f, 'relu', 0, cond) / 'selected.pt'), True))
        q = np.load(OUT / f'models/fold{f}_pca_init_{cond}.npz')
        out.append(('relu_trained', cond, q['W'].astype(np.float64), q['b'].astype(np.float64), True))
    out.append(('linear_selected', 'high', *state(unit(f, 'linear', 0, 'high') / 'selected.pt'), False))
    return out


def slim(e):
    e = dict(e)
    e.pop('prefix_curve', None)
    return e


def main(folds):
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    adt = np.load(OUT / 'hao_adt_tcells.npz')
    assert np.array_equal(adt['cell_id'], m['cell_id'])
    proteins = adt['protein']
    for f in folds:
        start = time.monotonic()
        ix, genes, xg, symbols = fold(f)
        sets = {'t': ix['training'], 'v': ix['validation'], 's': ix['test']}
        mk = marker_index(symbols, GDT)
        is_g = {k: labels[v] == 'gdT' for k, v in sets.items()}
        xtr = xg[sets['t']]
        mean = np.asarray(xtr.mean(0)).ravel()
        var = np.asarray(xtr.multiply(xtr).mean(0)).ravel() - mean ** 2
        det = np.asarray((xtr > 0).mean(0)).ravel()
        hv = np.sort(np.argsort(-np.where(det >= .01, var, -1))[:4000])
        H = {k: xg[v][:, hv].toarray().astype(np.float32) for k, v in sets.items()}
        P = {k: adt['clr'][v].astype(np.float64) for k, v in sets.items()}
        M = {k: np.asarray(xg[v][:, mk].todense(), dtype=np.float64) for k, v in sets.items()}
        # programs
        sub = np.random.default_rng(31 + f).choice(len(sets['t']), min(30000, len(sets['t'])), replace=False)
        progs = {}
        for k in (100, 200):
            h0, loss0 = nmf_fit(H['t'][sub], k, seed=0)
            h1, _ = nmf_fit(H['t'][sub], k, seed=1)
            match = (h0 @ h1.T).max(1)
            acts = {s: nmf_project(H[s], h0).astype(np.float64) for s in sets}
            ok = np.all([acts[s].std(0) > 0 for s in sets], axis=0)
            auc = np.array([roc_auc_score(is_g['t'], acts['t'][:, j]) if ok[j] else .5 for j in range(k)])
            thr = .1 * np.quantile(acts['t'], .99, axis=0)
            progs[k] = {'acts': {s: acts[s][:, ok] for s in sets}, 'stable': (match >= .8)[ok], 'match': match[ok],
                        'gdt_auc': auc[ok], 'active_fraction': (acts['t'] > thr).mean(0)[ok], 'loss': loss0, 'kept': int(ok.sum())}
            print('G-hao', f, 'NMF K', k, 'kept', int(ok.sum()), 'stable', int(progs[k]['stable'].sum()),
                  'gdT-enriched (AUC>=.8)', int((auc[ok] >= .8).sum()), 'median active fraction %.3f' % np.median(progs[k]['active_fraction']), flush=True)
        # exact variance ceiling for all genes on the test cells
        xt = _t(xg[sets['s']].toarray())
        c = (xt - xt.mean(0)).double()
        tv = float((c * c).sum() / len(c))
        evc = torch.linalg.eigvalsh((c @ c.T) / len(c)).flip(0).clamp_min(0)
        var_ceiling = float(evc[:WIDTH + 1].sum())
        del c
        torch.cuda.empty_cache()
        rows = []
        info = {'fold': f, 'genes': int(len(genes)), 'test_cells': int(len(sets['s'])), 'total_variance': tv, 'variance_ceiling_51': var_ceiling,
                'programs': {str(k): {'kept': v['kept'], 'stable': int(v['stable'].sum()), 'gdt_enriched': int((v['gdt_auc'] >= .8).sum()),
                                      'gdt_auc': v['gdt_auc'], 'stable_mask': v['stable'], 'active_fraction': v['active_fraction']} for k, v in progs.items()},
                'proteins': proteins.tolist(),
                'protein_gdt_auc': [float(roc_auc_score(is_g['t'], P['t'][:, j])) for j in range(P['t'].shape[1])]}
        # can these programs be superposed at width 50 at all? the anchor's toy model trained on the programs themselves
        for k in (100, 200):
            a = progs[k]['acts']
            scale = np.quantile(a['t'], .999, axis=0)
            scale = np.where(scale > 0, scale, 1)
            wt, bt = train_tied(a['t'] / scale, WIDTH, True, steps=6000, seed=0)
            own = r2_test(decode(a['s'] / scale, wt, bt, True), a['s'] / scale)
            ro = fit_readouts((a['t'] / scale) @ wt.T, a['t'], (a['v'] / scale) @ wt.T, a['v'], (a['s'] / scale) @ wt.T, a['s'])
            info['programs'][str(k)]['toy_model'] = {'own_decoder': slim(excess(own, a['s'], WIDTH)), 'mlp_readout': slim(excess(ro['nl'], a['s'], WIDTH, ro['nl_val'])),
                                                     'linear_readout': slim(excess(ro['lin'], a['s'], WIDTH))}
            t = info['programs'][str(k)]['toy_model']
            print('G-hao', f, 'toy model on programs K', k, 'own S %.1f mlp S %.1f ceiling %.1f excess own %+.1f mlp %+.1f' % (
                t['own_decoder']['S'], t['mlp_readout']['S'], t['mlp_readout']['ceiling'], t['own_decoder']['excess'], t['mlp_readout']['excess']), flush=True)
        save(OUT / f'G_hao_info_fold{f}.json', info)
        for name, cond, w, b, relu in codes_for(f):
            z = {k: np.asarray(xg[v] @ w.T) for k, v in sets.items()}
            rec = {'fold': f, 'code': name, 'condition': cond}
            # all genes, the model's own decoder
            wt_, bt_ = _t(w), _t(b)
            sse = 0.
            for i in range(0, len(xt), 2048):
                p = (xt[i:i + 2048] @ wt_.T) @ wt_ + bt_
                if relu or name == 'pca':
                    pc = p.relu()
                    if name == 'pca':
                        rec['own_explained_variance_unclipped'] = rec.get('own_explained_variance_unclipped', 0.) + float(((p - xt[i:i + 2048]).double() ** 2).sum())
                    p = pc
                sse += float(((p - xt[i:i + 2048]).double() ** 2).sum())
            rec['own_explained_variance'] = tv - sse / len(xt)
            if name == 'pca':
                rec['own_explained_variance_unclipped'] = tv - rec['own_explained_variance_unclipped'] / len(xt)
            rec['own_variance_excess'] = rec['own_explained_variance'] - var_ceiling
            # markers, with and without the marker's own contribution to the code
            ro = fit_readouts(z['t'], M['t'], z['v'], M['v'], z['s'], M['s'], epochs=80, patience=8, return_pred=True)
            g = is_g['s']
            rec['markers'] = {}
            for j, sym in enumerate(GDT):
                zm = {k: z[k] - np.outer(M[k][:, j], w[:, mk[j]]) for k in sets}
                r1 = fit_readouts(zm['t'], M['t'][:, [j]], zm['v'], M['v'][:, [j]], zm['s'], M['s'][:, [j]], epochs=80, patience=8, return_pred=True)
                def within(pred):
                    # offset-free: correlation between prediction and truth inside held-out gamma-delta cells
                    v = pred[g][:, 0 if pred.shape[1] == 1 else j]
                    t = M['s'][g][:, j]
                    return float(np.corrcoef(v, t)[0, 1]) if v.std() > 0 and t.std() > 0 else 0.
                rec['markers'][sym] = {'r2_lin': float(ro['lin'][j]), 'r2_mlp': float(ro['nl'][j]),
                                       'r2_lin_without_own': float(r1['lin'][0]), 'r2_mlp_without_own': float(r1['nl'][0]),
                                       'within_gdt_corr_mlp': within(ro['pred_nl']), 'within_gdt_corr_lin': within(ro['pred_lin']),
                                       'within_gdt_corr_mlp_without_own': within(r1['pred_nl'])}
            # proteins
            ro = fit_readouts(z['t'], P['t'], z['v'], P['v'], z['s'], P['s'], epochs=100, patience=8)
            rec['proteins'] = {'lin': slim(excess(ro['lin'], P['s'], WIDTH)), 'mlp': slim(excess(ro['nl'], P['s'], WIDTH, ro['nl_val'])),
                               'r2_lin': ro['lin'], 'r2_mlp': ro['nl']}
            # programs
            for k in ((100, 200) if cond == 'high' else (100,)):
                a = progs[k]['acts']
                ro = fit_readouts(z['t'], a['t'], z['v'], a['v'], z['s'], a['s'], epochs=100, patience=8)
                st = progs[k]['stable']
                e = {'lin': slim(excess(ro['lin'], a['s'], WIDTH)), 'mlp': slim(excess(ro['nl'], a['s'], WIDTH, ro['nl_val'])),
                     'r2_lin': ro['lin'], 'r2_mlp': ro['nl']}
                if st.sum() > WIDTH + 2:
                    e['mlp_stable_only'] = slim(excess(ro['nl'][st], a['s'][:, st], WIDTH, ro['nl_val'][st]))
                rec[f'programs_{k}'] = e
            # 4,000 variable genes as features
            if cond == 'high':
                ok = np.all([H[s].std(0) > 0 for s in sets], axis=0)
                ro = fit_readouts(z['t'], H['t'][:, ok].astype(np.float64), z['v'], H['v'][:, ok].astype(np.float64), z['s'], H['s'][:, ok].astype(np.float64), epochs=100, patience=8)
                rec['genes_4000'] = {'lin': slim(excess(ro['lin'], H['s'][:, ok], WIDTH)), 'mlp': slim(excess(ro['nl'], H['s'][:, ok], WIDTH, ro['nl_val']))}
            rows.append(rec)
            mm = rec['markers']['TRDC']
            print('G-hao', f, name, cond, 'own var %.1f (ceiling %.1f) | TRDC r2 lin %.3f mlp %.3f, without own %.3f/%.3f, within-gdT corr %.3f | proteins S lin %.1f mlp %.1f ceiling %.1f | programs100 S lin %.1f mlp %.1f ceiling %.1f prefix %+.1f | %.0fs' % (
                rec['own_explained_variance'], var_ceiling, mm['r2_lin'], mm['r2_mlp'], mm['r2_lin_without_own'], mm['r2_mlp_without_own'], mm['within_gdt_corr_mlp'],
                rec['proteins']['lin']['S'], rec['proteins']['mlp']['S'], rec['proteins']['mlp']['ceiling'],
                rec['programs_100']['lin']['S'], rec['programs_100']['mlp']['S'], rec['programs_100']['mlp']['ceiling'], rec['programs_100']['mlp'].get('prefix_excess', float('nan')),
                time.monotonic() - start), flush=True)
            save(OUT / f'G_hao_fold{f}.json', rows)
        del xt
        torch.cuda.empty_cache()
    print('G_HAO_DONE', folds, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2, 3])
