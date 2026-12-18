"""Step 2. Matched rarity conditions: population share, target count and loss weighting.

See step2_rarity/PROTOCOL_STEP2.md. Inputs are read-only; writes only under step2_rarity/.
Usage: s2_rarity_grid.py TARGET FOLD DRAW            full run for one target, fold and sample draw
       s2_rarity_grid.py TARGET FOLD DRAW --timing   fit two small conditions, report seconds, evaluate nothing
"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4'
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/work/rare-cell-study')
REVIEW = ROOT / 'claude_review_20261118'
HERE = ROOT / 'robustness_extension_2026-11-19'
OUT = HERE / 'step2_rarity/output'
sys.path.insert(0, str(REVIEW / 'scripts'))
from common import meta, fold, marker_index, GDT, MAIT, DATA, RAR, WIDTH, _cache  # noqa: E402
from d_readouts import logistic, scores                                            # noqa: E402  existing classifier readout
from f_weighted_large import draw, exact_pca                                       # noqa: E402  existing sampler and exact PCA
from s1_marker_input import arrays, fit_ridge, marker_metrics, sha, write          # noqa: E402  Step 1 ridge readout and metrics

dev = torch.device('cuda')
PANELS = {'gdT': GDT, 'MAIT': MAIT}
CONTROL = {'gdT': 'MAIT', 'MAIT': 'gdT'}
N_FULL, PRESENTATIONS = 28000, 400 * 28000
# name: (target cells, total cells, weighted)
CONDITIONS = {'A': (140, 28000, False), 'AW': (140, 28000, True), 'B': (140, 2800, False),
              'C': (50, 10000, False), 'CW': (50, 10000, True), 'E': (500, 10000, False)}


def build_samples(f, target, drawn, labels, donors):
    """Nested samples. The 28,000-cell sample uses the 140-cell follow-up's sampler, so gdT draw 0 is that sample."""
    sp = np.load(DATA / f'readouts_fold{f}/split_seed0.npz')
    rep = np.array([_cache['ci'][c] for c in sp['representation_cells']])
    rng = np.random.default_rng(27000 + drawn)
    pool_t = rep[labels[rep] == target]
    t140 = draw(pool_t, donors, 140, rng)
    strata = np.char.add(np.char.add(donors.astype(str), '|'), labels.astype(str))
    o27860 = draw(rep[labels[rep] != target], strata, N_FULL - 140, rng)
    rng2 = np.random.default_rng(41000 + 10 * drawn + (0 if target == 'gdT' else 1))
    t50 = draw(t140, donors, 50, rng2)
    t500 = np.r_[t140, draw(np.setdiff1d(pool_t, t140), donors, 360, rng2)]
    o9950 = draw(o27860, strata, 9950, rng2)
    o9500 = draw(o9950, strata, 9500, rng2)
    o2660 = draw(o9500, strata, 2660, rng2)
    assert set(t50) <= set(t140) <= set(t500) and set(o2660) <= set(o9500) <= set(o9950) <= set(o27860)
    sets = {'A': (t140, o27860), 'B': (t140, o2660), 'C': (t50, o9950), 'E': (t500, o9500)}
    out = {}
    for name, (n, total, weighted) in CONDITIONS.items():
        tg, ot = sets[name.rstrip('W')]
        idx = np.sort(np.r_[tg, ot])
        assert len(idx) == total == len(set(idx)) and int(np.sum(labels[idx] == target)) == n
        out[name] = idx
    return out


def loss_weights(is_target, weighted):
    w = np.ones(len(is_target))
    if weighted:
        p = float(is_target.mean())
        w[is_target] = .05 * (1 - p) / (p * .95)
        w /= w.mean()
        assert np.isclose(w[is_target].sum() / w.sum(), .05)
    return w


def dual_pca(xs, w):
    """Exact weighted PCA through the cell-by-cell Gram matrix, for samples with fewer cells than genes."""
    a = torch.as_tensor(xs.toarray(), dtype=torch.float64, device=dev)
    wn = torch.as_tensor(w / w.sum(), device=dev)
    mu = (wn[:, None] * a).sum(0)
    a.sub_(mu).mul_(wn.sqrt()[:, None])
    ev, u = torch.linalg.eigh(a @ a.T)
    ev, u = ev.flip(0)[:200].clamp_min(0), u.flip(1)[:, :WIDTH].contiguous()
    v = (a.T @ u) / ev[:WIDTH].sqrt()
    z = a @ v
    h = (z * z / ev[:WIDTH]).sum(1)
    energy = (a * a).sum(1)
    resid = float(torch.linalg.norm(a.T @ z - v * ev[:WIDTH]) / torch.linalg.norm(ev[:WIDTH]))
    orth = float(torch.linalg.norm(v.T @ v - torch.eye(WIDTH, device=dev, dtype=torch.float64)))
    assert orth < 1e-8, orth
    out = (mu.cpu().numpy(), v.T.cpu().numpy(), ev.cpu().numpy(), h.cpu().numpy(), energy.cpu().numpy(), resid)
    del a, u, v, z
    torch.cuda.empty_cache()
    return out


def train_relu(xs, w0, mu, wts, seed, epochs, keep):
    """Tied ReLU model started from the exact PCA solution; same optimizer, rate and batching as the 140-cell follow-up."""
    a = torch.as_tensor(xs.toarray(), device=dev)
    w = torch.nn.Parameter(torch.as_tensor(w0, dtype=torch.float32, device=dev))
    b = torch.nn.Parameter(torch.as_tensor(mu - w0.T @ (w0 @ mu), dtype=torch.float32, device=dev))
    wt = torch.as_tensor(wts, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam([w, b], lr=3e-4)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    out, updates = {}, 0
    for epoch in range(epochs + 1):
        if epoch in keep:
            out[epoch] = (w.detach().cpu().numpy().astype(np.float64), b.detach().cpu().numpy().astype(np.float64), updates)
        if epoch == epochs:
            break
        for bi in torch.randperm(len(a), device=dev).split(1024):
            opt.zero_grad(set_to_none=True)
            pred = ((a[bi] @ w.T) @ w + b).relu()
            (((pred - a[bi]) ** 2).mean(1) * wt[bi]).mean().backward()
            opt.step()
            updates += 1
    del a
    torch.cuda.empty_cache()
    return out


def classify(z, y, dv, ds):
    mu, sd = z['training'].mean(0), z['training'].std(0)
    sd = np.where(sd > 1e-10, sd, 1)
    zt, zv, zs = [((z[k] - mu) / sd).astype(np.float32) for k in ('training', 'validation', 'test')]
    p, info = logistic(zt, y['training'], zv, y['validation'], dv, zs)
    per = scores(y['test'], p, ds)
    return {'AP': float(np.mean([v['AP'] for v in per.values()])), 'by_donor': per, 'selection': info}, p


def evaluate(w, b, relu, c):
    """All held-out measures for one representation. Nothing here feeds back into fitting or selection."""
    ix, mk, d, y, lab = c['ix'], c['mk'], c['d'], c['y'], c['lab']
    z = {k: np.asarray(c['xs'][k] @ w.T) for k in ix}
    res, probs = {}, {}
    res['target'], probs['target'] = classify(z, lab['target'], d['validation'], d['test'])
    res['control_population'], _ = classify(z, lab['control'], d['validation'], d['test'])
    zr = {k: z[k] - y[k] @ w[:, mk].T for k in ix}
    res['target_markers_removed'], probs['target_markers_removed'] = classify(zr, lab['target'], d['validation'], d['test'])
    t = {k: lab['target'][k].astype(bool) for k in ix}
    orig = z['test'] @ w[:, mk] + b[mk]
    if relu:
        orig = np.maximum(orig, 0)
    res['markers'] = {}
    for j, g in enumerate(c['panel']):
        yj = {k: y[k][:, [j]] for k in ix}
        own = {k: z[k] - y[k][:, [j]] * w[:, mk[j]][None, :] for k in ix}
        out = {'column_norm': float(np.linalg.norm(w[:, mk[j]])),
               'original_decoder': marker_metrics(y['test'][:, j], orig[:, j], d['test'], t['test'], c['ref_all'][j], c['ref_det'][j])['summary'] | {
                   'by_donor': {r['donor']: {q: r[q] for q in ('mse', 'offset2', 'centered_error', 'correlation', 'detection_auc')}
                                for r in marker_metrics(y['test'][:, j], orig[:, j], d['test'], t['test'], c['ref_all'][j], c['ref_det'][j])['donors']}}}
        for arm, code in [('ridge_intact', z), ('ridge_own_removed', own)]:
            zz, yt1, ym1, ys1 = arrays(code, yj)
            c1, s1 = fit_ridge(zz, yt1, yj['validation'], d['validation'], t['validation'], ym1, ys1)
            mm = marker_metrics(y['test'][:, j], ((zz['test'] @ c1) * ys1 + ym1).ravel(), d['test'], t['test'], c['ref_all'][j], c['ref_det'][j])
            out[arm] = mm['summary'] | {'alpha': s1['alpha'], 'boundary': s1['boundary'],
                                        'by_donor': {r['donor']: {q: r[q] for q in ('mse', 'offset2', 'centered_error', 'correlation', 'detection_auc')} for r in mm['donors']}}
        res['markers'][g] = out
    cell = {}
    for name, xd, dn in [('test_target', c['dense_target'], c['donor_target']), ('test_other_sample', c['dense_other'], c['donor_other'])]:
        pred = (xd @ w.T) @ w + b
        if relu:
            pred = np.maximum(pred, 0)
        e = ((pred - xd) ** 2).mean(1)
        cell[name] = float(np.mean([e[dn == k].mean() for k in np.unique(dn)]))
    res['whole_cell_mse'] = cell
    return res, probs


def main(target, f, drawn, timing):
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    ix, genes, xg, symbols = fold(f)
    panel = PANELS[target]
    mk = marker_index(symbols, panel)
    samples = build_samples(f, target, drawn, labels, donors)
    if target == 'gdT' and drawn == 0:      # draw 0 is the sample of the 140-cell follow-up
        assert np.array_equal(np.load(REVIEW / f'out/pca_large/sample_fold{f}.npz')['cell_id'], m['cell_id'][samples['A']])
    if timing:
        rows = []
        for name in ['B', 'C']:
            n, total, weighted = CONDITIONS[name]
            idx = samples[name]
            wts = loss_weights(labels[idx] == target, weighted)
            t0 = time.monotonic()
            mu, comp, ev, h, energy, resid = dual_pca(xg[idx], wts)
            torch.cuda.synchronize()
            t1 = time.monotonic()
            epochs = round(PRESENTATIONS / total)
            train_relu(xg[idx], comp.astype(np.float32).astype(np.float64), mu.astype(np.float32).astype(np.float64), wts, drawn, epochs, {epochs})
            torch.cuda.synchronize()
            rows.append({'condition': name, 'cells': total, 'epochs': epochs, 'pca_seconds': t1 - t0, 'relu_seconds': time.monotonic() - t1, 'pca_residual': resid})
            print('TIMING', rows[-1], flush=True)
        write(HERE / f'step2_rarity/TIMING_{target}_fold{f}_draw{drawn}.json', {'rows': rows, 'note': 'fits only; no held-out quantity was computed'})
        return
    dest = OUT / target / f'fold{f}_draw{drawn}'
    dest.mkdir(parents=True, exist_ok=False)
    protocol = HERE / 'step2_rarity/PROTOCOL_STEP2.md'
    files = [DATA / 'log_tcells.npz', DATA / 'metadata.npz', RAR / f'fold{f}/split.npz', DATA / f'readouts_fold{f}/split_seed0.npz',
             protocol, Path(__file__), HERE / 'scripts/s1_marker_input.py', REVIEW / 'scripts/common.py', REVIEW / 'scripts/d_readouts.py', REVIEW / 'scripts/f_weighted_large.py']
    hashes = {str(p): sha(p) for p in files}
    write(dest / 'BEFORE_FITTING.json', {'utc': datetime.now(timezone.utc).isoformat(), 'target': target, 'fold': f, 'draw': drawn, 'source_hashes': hashes})
    np.savez_compressed(dest / 'samples.npz', **{k: m['cell_id'][v] for k, v in samples.items()})
    d = {k: donors[v] for k, v in ix.items()}
    for a, b in [('training', 'validation'), ('training', 'test'), ('validation', 'test')]:
        assert not set(ix[a]) & set(ix[b]) and not set(d[a]) & set(d[b])
    xs = {k: xg[v].tocsc() for k, v in ix.items()}
    y = {k: xs[k][:, mk].toarray().astype(float) for k in ix}
    lab = {'target': {k: (labels[v] == target).astype(int) for k, v in ix.items()},
           'control': {k: (labels[v] == CONTROL[target]).astype(int) for k, v in ix.items()}}
    tt = lab['target']['training'].astype(bool)
    test = ix['test']
    tgt_test = test[labels[test] == target]
    oth_test = np.random.default_rng(5000 + f).permutation(test[labels[test] != target])[:2000]
    c = {'ix': ix, 'mk': mk, 'd': d, 'y': y, 'lab': lab, 'xs': xs, 'panel': panel,
         'ref_all': y['training'][tt].mean(0),
         'ref_det': np.array([y['training'][tt][:, j][y['training'][tt][:, j] > 0].mean() for j in range(3)]),
         'dense_target': xg[tgt_test].toarray().astype(np.float64), 'donor_target': donors[tgt_test],
         'dense_other': xg[oth_test].toarray().astype(np.float64), 'donor_other': donors[oth_test]}
    records, probabilities = [], {}
    for name, (n, total, weighted) in CONDITIONS.items():
        t0 = time.monotonic()
        idx = samples[name]
        is_t = labels[idx] == target
        wts = loss_weights(is_t, weighted)
        mu, comp, ev, h, energy, resid = (exact_pca if total >= xg.shape[1] else dual_pca)(xg[idx], wts)
        comp, mu = comp.astype(np.float32).astype(np.float64), mu.astype(np.float32).astype(np.float64)     # what is saved is what is used
        xi = xg[idx]
        mt, mo = np.asarray(xi[is_t].mean(0)).ravel(), np.asarray(xi[~is_t].mean(0)).ravel()
        vt = float(np.asarray(xi[is_t].multiply(xi[is_t]).mean(0)).sum() - mt @ mt)
        vo = float(np.asarray(xi[~is_t].multiply(xi[~is_t]).mean(0)).sum() - mo @ mo)
        dist2 = float((mt - mo) @ (mt - mo) - vt / is_t.sum() - vo / (~is_t).sum())
        share_w = float(wts[is_t].sum() / wts.sum())
        info = {'condition': name, 'target_cells': int(n), 'cells': int(total), 'population_share': n / total, 'loss_share': share_w,
                'target_cells_by_donor': {str(k): int(np.sum(donors[idx[is_t]] == k)) for k in np.unique(donors[idx])},
                'cells_by_donor': {str(k): int(np.sum(donors[idx] == k)) for k in np.unique(donors[idx])},
                'pca_residual': resid, 'eigenvalue_50': float(ev[49]), 'eigenvalue_51': float(ev[50]),
                'target_cell_leverage_sum': float(h[is_t].sum()), 'squared_centroid_distance_in_sample': dist2,
                'between_group_variance_at_loss_share': share_w * (1 - share_w) * dist2}
        epochs = round(PRESENTATIONS / total)
        fits = train_relu(xi, comp, mu, wts, drawn, epochs, {400, epochs})
        info['relu_epochs'] = epochs
        info['fit_seconds'] = time.monotonic() - t0
        reps = [('pca', comp, mu - comp.T @ (comp @ mu), False, None)]
        reps += [('relu_matched_presentations', fits[epochs][0], fits[epochs][1], True, fits[epochs][2])]
        if epochs != 400:
            reps += [('relu_400_epochs', fits[400][0], fits[400][1], True, fits[400][2])]
        np.savez_compressed(dest / f'models_{name}.npz', components=comp.astype(np.float32), mean=mu.astype(np.float32), eigenvalues=ev, weights=wts,
                            W=fits[epochs][0].astype(np.float32), b=fits[epochs][1].astype(np.float32),
                            W_400=fits[400][0].astype(np.float32), b_400=fits[400][1].astype(np.float32))
        for rep, w, b, relu, updates in reps:
            res, probs = evaluate(w, b, relu, c)
            records.append({**info, 'representation': rep, 'updates': updates, **res})
            for k, v in probs.items():
                probabilities[f'{name}_{rep}_{k}'] = v.astype(np.float32)
            mkr = res['markers'][panel[2]]
            print('S2', target, f, drawn, name, rep, 'AP %.3f | markers removed %.3f | control %.3f | %s norm %.2f decoder mse %.2f ridge corr %.3f -> %.3f | lev %.1f ev50 %.2f | %.0fs' % (
                res['target']['AP'], res['target_markers_removed']['AP'], res['control_population']['AP'], panel[2], mkr['column_norm'],
                mkr['original_decoder']['mse'], mkr['ridge_intact']['correlation'] or 0, mkr['ridge_own_removed']['correlation'] or 0,
                info['target_cell_leverage_sum'], info['eigenvalue_50'], time.monotonic() - t0), flush=True)
        write(dest / 'RESULTS.json', records)
    np.savez_compressed(dest / 'probabilities.npz', test_ids=m['cell_id'][ix['test']], test_donors=d['test'],
                        test_target=lab['target']['test'], **probabilities)
    assert all(sha(p) == h for p, h in hashes.items())
    import sklearn
    write(dest / 'AUDIT.json', {'status': 'passed', 'unchanged_inputs': hashes, 'seconds': time.monotonic() - started,
          'evaluation_prevalence': {k: float(lab['target'][k].mean()) for k in ix}, 'donors': {k: np.unique(v).tolist() for k, v in d.items()},
          'torch': torch.__version__, 'numpy': np.__version__, 'sklearn': sklearn.__version__, 'gpu': torch.cuda.get_device_name(0)})
    print('S2_DONE', target, f, drawn, round(time.monotonic() - started), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), '--timing' in sys.argv)
