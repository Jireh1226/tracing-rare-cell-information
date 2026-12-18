"""Read-only follow-up (2026-12-13): do the weighted fits place their own fitted target cells inside the encoder subspace?
Cell leverage = share of a cell's centred expression vector (squared length) lying in the encoder row space.
Also: ReLU gate statistics restricted to output units that are not dead. CPU only.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[k] = '4'
from pathlib import Path
import json
import numpy as np
from scipy import sparse
import torch
out = Path(__file__).resolve().parent
root = Path('reproduction_20261118/output/hao')
with np.load(root / 'metadata.npz') as o:
    meta = dict(o)
x = sparse.load_npz(root / 'log_tcells.npz').tocsr()
ci = {c: i for i, c in enumerate(meta['cell_id'])}
gi = {g: i for i, g in enumerate(meta['gene_id'])}
labels = meta['celltype.l2']
rng = np.random.default_rng(20261213)
res = []
for fold in range(4):
    folder = root / 'rarity_mechanism' / f'fold{fold}'
    with np.load(folder / 'split.npz') as o:
        split = dict(o)
    genes = np.array([gi[i] for i in split['genes']])
    train = np.array([ci[i] for i in split['training_cells']])
    test = np.array([ci[i] for i in split['test_cells']])
    ix = np.r_[train, test]
    ntr = len(train)
    pos = {c: k for k, c in enumerate(meta['cell_id'][ix])}
    xx = x[ix][:, genes].astype(np.float64).tocsr()
    y = labels[ix] == 'gdT'
    istest = np.arange(len(ix)) >= ntr
    sq = np.asarray(xx.multiply(xx).sum(axis=1)).ravel()
    sub = rng.choice(np.flatnonzero(istest), 2000, replace=False)
    Xsub = xx[sub].toarray()
    for arch, seeds in [('relu', range(3)), ('linear', [0]), ('pca', [0])]:
        for seed in seeds:
            for c in ['high', 'low', 'weighted']:
                samp = np.load(folder / f'sample_{seed}_{c}.npz')
                srow = np.array([pos[s] for s in samp['cell_id']])
                ins = np.zeros(len(ix), bool)
                ins[srow] = True
                if arch == 'pca':
                    with np.load(folder / f'linear_0_{c}' / 'pca_reference.npz') as o:
                        W, mu = o['components'].astype(float), o['mean'].astype(float)
                    b = None
                else:
                    p = torch.load(folder / f'{arch}_{seed}_{c}' / 'selected.pt', weights_only=True, map_location='cpu')
                    W, b = p['W'].numpy().astype(float), p['b'].numpy().astype(float)
                    mu = np.asarray(xx[srow].mean(axis=0)).ravel()
                q = np.linalg.qr(W.T)[0]
                proj = np.asarray(xx @ q) - mu @ q
                tot = sq - 2 * np.asarray(xx @ mu).ravel() + mu @ mu
                lev = np.sum(proj ** 2, axis=1) / tot
                groups = dict(fitted_target=ins & y, unseen_fit_donor_target=~ins & ~istest & y, test_target=istest & y,
                              fitted_nontarget=ins & ~y, unseen_fit_donor_nontarget=~ins & ~istest & ~y, test_nontarget=istest & ~y)
                r = dict(fold=fold, arch=arch, seed=seed, condition=c,
                         cell_leverage={k: dict(n=int(m.sum()), mean=float(lev[m].mean()), median=float(np.median(lev[m]))) for k, m in groups.items()})
                if arch == 'relu':
                    pre = np.asarray(xx[sub] @ W.T) @ W + b
                    alive = pre.max(0) > 0
                    zero = Xsub == 0
                    r['gate_alive_units'] = dict(alive=int(alive.sum()), closed_when_absent=float((pre[:, alive][zero[:, alive]] <= 0).mean()),
                                                 closed_when_present=float((pre[:, alive][~zero[:, alive]] <= 0).mean()),
                                                 share_of_expression_in_dead_units=float(Xsub[:, ~alive].sum() / Xsub.sum()),
                                                 share_of_squared_expression_in_dead_units=float((Xsub[:, ~alive] ** 2).sum() / (Xsub ** 2).sum()))
                res.append(r)
    print('fold', fold, flush=True)
(out / 'memorization_results.json').write_text(json.dumps(res, indent=1) + '\n')
