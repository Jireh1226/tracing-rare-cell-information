"""Stage 2 fits (SPEC.md section 6): exact weighted PCA and the tied ReLU autoencoder for one unit. Saves models only.

Only training cells are loaded. Nothing held out is read and nothing is evaluated here; that is s2_eval.py.
Usage: s2_fit.py protein TARGET FOLD DRAW [--no-relu-200]    every fit of one unit
       s2_fit.py published gdT FOLD 0                       code-path check: conditions A and AW of Step 2 at d = 50
       s2_fit.py protein TARGET FOLD DRAW --timing          timed fits, nothing saved
"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import fw
from common import meta, fold, DATA, RAR
from s2_rarity_grid import train_relu, build_samples       # existing training loop (Adam 3e-4, batch 1,024, PCA start) and Step 2 sampler

dev = torch.device('cuda')


def weighted_pca(xs, w, k):
    """Exact weighted PCA, the arithmetic of Step 2 with the leading k components returned instead of 50."""
    a = torch.as_tensor(xs.toarray(), dtype=torch.float64, device=dev)
    wn = torch.as_tensor(w / w.sum(), device=dev)
    mu = (wn[:, None] * a).sum(0)
    a.sub_(mu).mul_(wn.sqrt()[:, None])
    if a.shape[0] >= a.shape[1]:
        cov = a.T @ a
        ev, v = torch.linalg.eigh(cov)
        del cov
        ev, v = ev.flip(0)[:fw.N_EIGENVALUES].clamp_min(0), v.flip(1)[:, :k].contiguous()
    else:
        ev, u = torch.linalg.eigh(a @ a.T)
        ev, u = ev.flip(0)[:fw.N_EIGENVALUES].clamp_min(0), u.flip(1)[:, :k].contiguous()
        v = (a.T @ u) / ev[:k].sqrt()
        del u
    z = a @ v
    resid = float(torch.linalg.norm(a.T @ z - v * ev[:k]) / torch.linalg.norm(ev[:k]))
    orth = float(torch.linalg.norm(v.T @ v - torch.eye(k, device=dev, dtype=torch.float64)))
    assert resid < 1e-8 and orth < 1e-8, (resid, orth)
    out = (mu.cpu().numpy(), v.T.cpu().numpy(), ev.cpu().numpy(), resid)
    del a, v, z
    torch.cuda.empty_cache()
    return out


def fit(xi, wts, dims, seed, k):
    """One PCA decomposition and one ReLU fit per dimension. What is saved is what is used later (float32)."""
    t0 = time.monotonic()
    mu, comp, ev, resid = weighted_pca(xi, wts, k)
    comp, mu = comp.astype(np.float32).astype(np.float64), mu.astype(np.float32).astype(np.float64)
    torch.cuda.synchronize()
    seconds = {'pca': time.monotonic() - t0}
    epochs = fw.epochs_for(xi.shape[0])
    out = {'components': comp.astype(np.float32), 'mean': mu.astype(np.float32), 'eigenvalues': ev, 'weights': wts,
           'pca_residual': np.array(resid), 'epochs': np.array(epochs)}
    for d in dims:
        t1 = time.monotonic()
        fits = train_relu(xi, comp[:d], mu, wts, seed, epochs, {400, epochs})
        torch.cuda.synchronize()
        seconds[f'relu_{d}'] = time.monotonic() - t1
        out[f'W_{d}'], out[f'b_{d}'] = fits[epochs][0].astype(np.float32), fits[epochs][1].astype(np.float32)
        out[f'updates_{d}'] = np.array(fits[epochs][2])
        if epochs != 400 and d == 50:
            out['W400_50'], out['b400_50'] = fits[400][0].astype(np.float32), fits[400][1].astype(np.float32)
    return out, seconds


def main(mode, target, f, r, flags):
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    m = meta()
    ix, genes, xg, symbols = fold(f)
    scripts = [Path(__file__), fw.HERE / 'scripts/fw.py', fw.EXT / 'scripts/s2_rarity_grid.py', fw.REVIEW / 'scripts/common.py']
    data = [DATA / 'log_tcells.npz', DATA / 'metadata.npz', RAR / f'fold{f}/split.npz']
    if mode == 'published':
        assert target == 'gdT' and r == 0
        dest = fw.HERE / f'stage2/codepath/fold{f}'
        samples = build_samples(f, 'gdT', 0, m['celltype.l2'], m['donor'])
        jobs = [(c, samples[c], m['celltype.l2'][samples[c]] == 'gdT', .05 if c == 'AW' else None, (50,), 50, None) for c in ['A', 'AW']]
    else:
        dest = fw.HERE / f'stage2/fits/{fw.unit_name(target, f, r)}'
        sets, _ = fw.load_unit(target, f, r)
        data += [fw.HERE / 'stage2/labels_protein.npz', fw.HERE / f'stage2/samples/{fw.unit_name(target, f, r)}.npz']
        dims_all = tuple(d for d in fw.DIMS if not (d == 200 and '--no-relu-200' in flags))
        jobs = []
        for c in fw.CONDITIONS:                                   # every condition at d = 50 first
            idx, is_t, share = fw.sample_rows(sets, c)
            jobs.append((c, idx, is_t, share, dims_all if c in fw.DIM_SERIES else (50,), 200 if c in fw.DIM_SERIES else 50, None))
        idx, _, _ = fw.sample_rows(sets, 'A')                     # K1: 140 random background cells of that sample at a 5% loss share
        jobs.append(('K1', idx, np.isin(idx, sets['fake140']), .05, (50,), 50, None))
        keep = ~np.isin(symbols, fw.GATING_GENES)                 # K2: the gating genes removed from the input
        assert int((~keep).sum()) == len(fw.GATING_GENES)
        for c in fw.NOGATE:
            idx, is_t, share = fw.sample_rows(sets, c)
            jobs.append((c + '_nogate', idx, is_t, share, (50,), 50, keep))
    if '--timing' in flags:
        idx, is_t, share = fw.sample_rows(sets, 'AW')
        wts = fw.share_weights(is_t, share)
        t0 = time.monotonic()
        mu, comp, ev, resid = weighted_pca(xg[idx], wts, 200)
        torch.cuda.synchronize()
        print('TIMING pca 28,000 cells, 200 components: %.1f s' % (time.monotonic() - t0), flush=True)
        comp, mu = comp.astype(np.float32).astype(np.float64), mu.astype(np.float32).astype(np.float64)
        for d in (200, 100, 50, 5):
            t1 = time.monotonic()
            train_relu(xg[idx], comp[:d], mu, wts, r, 400, {400})
            torch.cuda.synchronize()
            print('TIMING relu d=%d, 400 epochs: %.1f s' % (d, time.monotonic() - t1), flush=True)
        return
    dest.mkdir(parents=True, exist_ok=False)
    files = scripts + data + [fw.HERE / 'SPEC.md']
    hashes = {str(p): fw.sha(p) for p in files}
    fw.write_json(dest / 'BEFORE_FITTING.json', {'utc': datetime.now(timezone.utc).isoformat(), 'mode': mode, 'target': target, 'fold': f, 'draw': r,
                                                'flags': flags, 'source_hashes': hashes})
    log = []
    for name, idx, is_t, share, dims, k, keep in jobs:
        assert np.all(np.isin(idx, ix['training'])) and len(set(idx)) == len(idx)
        wts = fw.share_weights(is_t, share)
        xi = xg[idx] if keep is None else xg[idx][:, keep]
        out, seconds = fit(xi, wts, dims, r, k)
        extra = {} if keep is None else {'gene_keep': keep}
        np.savez_compressed(dest / f'models_{name}.npz', cell_id=m['cell_id'][idx], weighted_group=is_t, **out, **extra)
        log.append({'condition': name, 'cells': int(len(idx)), 'group_cells': int(is_t.sum()), 'loss_share': float(wts[is_t].sum() / wts.sum()),
                    'dims': list(dims), 'pca_components_saved': k, 'pca_residual': float(out['pca_residual']), 'epochs': int(out['epochs']), 'seconds': seconds})
        print('FIT', mode, target, f, r, name, 'cells %d group %d loss share %.4f | dims %s | %s' % (
            len(idx), is_t.sum(), log[-1]['loss_share'], list(dims), ' '.join('%s %.0fs' % kv for kv in seconds.items())), flush=True)
    assert all(fw.sha(p) == h for p, h in hashes.items())
    fw.write_json(dest / 'FIT_DONE.json', {'status': 'complete', 'fits': log, 'seconds': time.monotonic() - started, 'unchanged_inputs': hashes,
                                           'torch': torch.__version__, 'numpy': np.__version__, 'gpu': torch.cuda.get_device_name(0)})
    print('FIT_DONE', mode, target, f, r, round(time.monotonic() - started), flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
