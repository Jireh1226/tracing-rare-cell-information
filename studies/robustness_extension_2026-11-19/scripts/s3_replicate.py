"""Step 3. Independent-cohort replication of the decoder-versus-information result. See step3_cohort/PROTOCOL_STEP3.md.

Usage: s3_replicate.py BLOCK DRAW
Reads only the prepared block matrices. Models, sampler, readouts and metrics are the development ones.
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4'
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

ROOT = Path('/work/rare-cell-study')
REVIEW = ROOT / 'claude_review_20261118'
HERE = ROOT / 'robustness_extension_2026-11-19'
S3 = HERE / 'step3_cohort'
sys.path.insert(0, str(REVIEW / 'scripts'))
sys.path.insert(0, str(HERE / 'scripts'))
from f_weighted_large import draw, exact_pca                                   # noqa: E402  development sampler and exact PCA
from s1_marker_input import arrays, fit_ridge, dmse, sha, write               # noqa: E402  development ridge readout
from s2_rarity_grid import loss_weights, dual_pca, train_relu, evaluate       # noqa: E402  same training and evaluation code as Step 2

TARGET, CONTROL, PANEL = 'gdT', 'MAIT', ['TRGV9', 'TRDV2', 'TRDC']
N_FULL, N_TARGET, EPOCHS = 28000, 140, 400


def donor_mean(e, donors):
    return float(np.mean([e[donors == k].mean() for k in np.unique(donors)]))


def main(block, drawn):
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    dest = S3 / f'output/block{block}_draw{drawn}'
    dest.mkdir(parents=True, exist_ok=False)
    files = [S3 / 'PROTOCOL_STEP3.md', S3 / 'DONOR_PLAN.json', S3 / f'blocks/block{block}_log.npz', S3 / f'blocks/block{block}_meta.npz', Path(__file__),
             HERE / 'scripts/s2_rarity_grid.py', HERE / 'scripts/s1_marker_input.py', REVIEW / 'scripts/d_readouts.py', REVIEW / 'scripts/f_weighted_large.py']
    hashes = {str(p): sha(p) for p in files}
    write(dest / 'BEFORE_FITTING.json', {'utc': datetime.now(timezone.utc).isoformat(), 'block': block, 'draw': drawn, 'source_hashes': hashes})
    meta = np.load(S3 / f'blocks/block{block}_meta.npz')
    genes = meta['genes_kept']
    xg = sparse.load_npz(S3 / f'blocks/block{block}_log.npz').tocsc()[:, genes].tocsr()
    labels, donors, role = meta['label_l2'].astype(str), meta['donor'].astype(str), meta['role'].astype(str)
    symbols = meta['gene_symbol'].astype(str)[genes]
    mk = np.array([int(np.flatnonzero(symbols == s)[0]) for s in PANEL])
    assert all(np.sum(symbols == s) == 1 for s in PANEL)
    ix = {'training': np.flatnonzero(role == 'fitting'), 'validation': np.flatnonzero(role == 'validation'), 'test': np.flatnonzero(role == 'test')}
    d = {k: donors[v] for k, v in ix.items()}
    for a, b in [('training', 'validation'), ('training', 'test'), ('validation', 'test')]:
        assert not set(d[a]) & set(d[b])
    assert [len(np.unique(d[k])) for k in ('training', 'validation', 'test')] == [4, 2, 2]
    # encoder sample: 140 target cells by donor, 27,860 others by donor and type (development sampler)
    pool = ix['training']
    rng = np.random.default_rng(27000 + drawn)
    tgt = draw(pool[labels[pool] == TARGET], donors, N_TARGET, rng)
    strata = np.char.add(np.char.add(donors, '|'), labels)
    oth = draw(pool[labels[pool] != TARGET], strata, N_FULL - N_TARGET, rng)
    idx = np.sort(np.r_[tgt, oth])
    assert len(set(idx)) == N_FULL
    np.savez_compressed(dest / 'sample.npz', cell_id=meta['cell_id'][idx])
    xs = {k: xg[v].tocsc() for k, v in ix.items()}
    y = {k: xs[k][:, mk].toarray().astype(float) for k in ix}
    lab = {'target': {k: (labels[v] == TARGET).astype(int) for k, v in ix.items()}, 'control': {k: (labels[v] == CONTROL).astype(int) for k, v in ix.items()}}
    t = {k: lab['target'][k].astype(bool) for k in ix}
    tt = t['training']
    test = ix['test']
    tgt_test = test[labels[test] == TARGET]
    oth_test = np.random.default_rng(5000 + block).permutation(test[labels[test] != TARGET])[:2000]
    c = {'ix': ix, 'mk': mk, 'd': d, 'y': y, 'lab': lab, 'xs': xs, 'panel': PANEL, 'ref_all': y['training'][tt].mean(0),
         'ref_det': np.array([y['training'][tt][:, j][y['training'][tt][:, j] > 0].mean() for j in range(3)]),
         'dense_target': xg[tgt_test].toarray().astype(np.float64), 'donor_target': donors[tgt_test],
         'dense_other': xg[oth_test].toarray().astype(np.float64), 'donor_other': donors[oth_test]}
    fit_tgt = pool[labels[pool] == TARGET]
    seen = np.isin(fit_tgt, idx)
    groups = {'fitted_target': fit_tgt[seen], 'unseen_fitting_donor_target': fit_tgt[~seen], 'test_target': tgt_test}
    dense = {g: xg[v].toarray().astype(np.float64) for g, v in groups.items()}
    reference = dmse(y['test'], np.broadcast_to(c['ref_all'], y['test'].shape), d['test'], t['test'])
    records, probabilities = [], {}
    is_t = labels[idx] == TARGET
    for name, weighted in [('uniform', False), ('weighted', True)]:
        t0 = time.monotonic()
        wts = loss_weights(is_t, weighted)
        mu, comp, ev, h, energy, resid = (exact_pca if N_FULL >= xg.shape[1] else dual_pca)(xg[idx], wts)
        assert resid < 1e-8, resid
        comp, mu = comp.astype(np.float32).astype(np.float64), mu.astype(np.float32).astype(np.float64)
        fits = train_relu(xg[idx], comp, mu, wts, drawn, EPOCHS, {EPOCHS})
        np.savez_compressed(dest / f'models_{name}.npz', components=comp.astype(np.float32), mean=mu.astype(np.float32), eigenvalues=ev, weights=wts,
                            W=fits[EPOCHS][0].astype(np.float32), b=fits[EPOCHS][1].astype(np.float32))
        info = {'block': block, 'draw': drawn, 'condition': name, 'loss_share': float(wts[is_t].sum() / wts.sum()), 'pca_residual': resid,
                'eigenvalue_50': float(ev[49]), 'eigenvalue_51': float(ev[50]), 'target_cell_leverage_sum': float(h[is_t].sum()),
                'target_cells_by_donor': {str(k): int(np.sum(donors[idx[is_t]] == k)) for k in np.unique(donors[idx])},
                'constant_reference_marker_mse': reference, 'fit_seconds': time.monotonic() - t0}
        for rep, w, b, relu in [('pca', comp, mu - comp.T @ (comp @ mu), False), ('relu', fits[EPOCHS][0], fits[EPOCHS][1], True)]:
            res, probs = evaluate(w, b, relu, c)
            z = {k: np.asarray(xs[k] @ w.T) for k in ix}
            zs, yt, ym, ys = arrays(z, y)
            coef, sel = fit_ridge(zs, yt, y['validation'], d['validation'], t['validation'], ym, ys)       # joint three-marker ridge (decoder-completion protocol)
            pred = (zs['test'] @ coef) * ys + ym
            orig = z['test'] @ w[:, mk] + b[mk]
            if relu:
                orig = np.maximum(orig, 0)
            by_donor = {str(k): {'decoder_marker_mse': float(np.mean((orig[(d['test'] == k) & t['test']] - y['test'][(d['test'] == k) & t['test']]) ** 2)),
                                 'ridge_marker_mse': float(np.mean((pred[(d['test'] == k) & t['test']] - y['test'][(d['test'] == k) & t['test']]) ** 2)),
                                 'n': int(np.sum((d['test'] == k) & t['test']))} for k in np.unique(d['test'])}
            gap = {}
            for g, xd in dense.items():
                p = (xd @ w.T) @ w + b
                if relu:
                    p = np.maximum(p, 0)
                gap[g] = {'n': int(len(xd)), 'marker_mse': donor_mean(((p[:, mk] - xd[:, mk]) ** 2).mean(1), donors[groups[g]]),
                          'cell_mse_all_genes': donor_mean(((p - xd) ** 2).mean(1), donors[groups[g]])}
            primary = {'decoder_marker_mse': dmse(y['test'], orig, d['test'], t['test']), 'ridge_marker_mse': dmse(y['test'], pred, d['test'], t['test']),
                       'ridge_selection': sel, 'by_donor': by_donor}
            assert abs(primary['decoder_marker_mse'] - np.mean([res['markers'][g]['original_decoder']['mse'] for g in PANEL])) < 1e-8
            records.append({**info, 'representation': rep, 'primary': primary, 'decoder_error_by_cell_group': gap, **res})
            for k, v in probs.items():
                probabilities[f'{name}_{rep}_{k}'] = v.astype(np.float32)
            print('S3', block, drawn, name, rep, 'AP %.3f | decoder mse %.2f ridge mse %.2f (constant %.2f) | TRDC corr %.3f -> %.3f | fitted %.2f | %.0fs' % (
                res['target']['AP'], primary['decoder_marker_mse'], primary['ridge_marker_mse'], reference, res['markers']['TRDC']['ridge_intact']['correlation'] or 0,
                res['markers']['TRDC']['ridge_own_removed']['correlation'] or 0, gap['fitted_target']['marker_mse'], time.monotonic() - t0), flush=True)
        write(dest / 'RESULTS.json', records)
    np.savez_compressed(dest / 'probabilities.npz', test_ids=meta['cell_id'][ix['test']], test_donors=d['test'], test_target=lab['target']['test'], **probabilities)
    assert all(sha(p) == v for p, v in hashes.items())
    import sklearn
    write(dest / 'AUDIT.json', {'status': 'passed', 'unchanged_inputs': hashes, 'seconds': time.monotonic() - started, 'genes': int(xg.shape[1]),
          'cells': {k: int(len(v)) for k, v in ix.items()}, 'target_cells': {k: int(v.sum()) for k, v in t.items()},
          'evaluation_prevalence': {k: float(lab['target'][k].mean()) for k in ix}, 'donors': {k: np.unique(v).tolist() for k, v in d.items()},
          'torch': torch.__version__, 'numpy': np.__version__, 'sklearn': sklearn.__version__, 'gpu': torch.cuda.get_device_name(0)})
    print('S3_DONE', block, drawn, round(time.monotonic() - started), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
