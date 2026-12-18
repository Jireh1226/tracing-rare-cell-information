"""D. Classifier readouts: replication, matched-step checkpoints, references and a trained-out MLP.

Same protocol as the study for the logistic readout (all fitting-donor labels, standardised code,
C chosen by validation-donor log loss, test donors scored once at the end). The MLP has the same
architecture as the study's (50-64-1) but is trained with minibatches until the validation loss
stops improving, instead of at most 400 full-batch steps.
Usage: d_readouts.py GROUP FOLD...   GROUP in {selected, matched, reference, review}
"""
import sys
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss

from common import (OUT, MS, CONDS, fold, state, unit, init_weights, save, meta)

dev = torch.device('cuda')
TARGET = 'gdT'


def macro_loss(y, p, d):
    return float(np.mean([log_loss(y[d == k], p[d == k], labels=[0, 1]) for k in np.unique(d)]))


def scores(y, p, d):
    return {k: {'AP': float(average_precision_score(y[d == k], p[d == k])),
                'log_loss': float(log_loss(y[d == k], p[d == k], labels=[0, 1]))} for k in np.unique(d)}


def logistic(zt, y, zv, yv, vd, zs):
    grid = [.001, .01, .1, 1., 10., 100.]
    fits = {}

    def fit(c):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            mdl = LogisticRegression(C=c, tol=1e-7, max_iter=5000, solver='lbfgs').fit(zt, y)
        fits[c] = (macro_loss(yv, mdl.predict_proba(zv)[:, 1], vd), mdl)
    for c in grid:
        fit(c)
    for _ in range(2):
        best = min(fits, key=lambda c: (fits[c][0], c))
        if best == min(fits):
            fit(best / 10)
        elif best == max(fits):
            fit(best * 10)
        else:
            break
    best = min(fits, key=lambda c: (fits[c][0], c))
    return fits[best][1].predict_proba(zs)[:, 1], {'C': best, 'validation_loss': fits[best][0],
                                                    'boundary': best in (min(fits), max(fits))}


def mlp(zt, y, zv, yv, vd, zs, seed):
    xt = torch.as_tensor(zt, device=dev)
    yt = torch.as_tensor(y.astype(np.float32)[:, None], device=dev)
    xv, xs = torch.as_tensor(zv, device=dev), torch.as_tensor(zs, device=dev)
    best = (np.inf, None, None)
    trials = []
    for lr in [1e-3, 3e-3]:
        for decay in [0., 1e-3]:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            net = torch.nn.Sequential(torch.nn.Linear(zt.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)).to(dev)
            opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=decay)
            top, top_epoch, top_state = np.inf, 0, None
            for epoch in range(1, 201):
                net.train()
                for idx in torch.randperm(len(xt), device=dev).split(1024):
                    opt.zero_grad(set_to_none=True)
                    torch.nn.functional.binary_cross_entropy_with_logits(net(xt[idx]), yt[idx]).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    vl = macro_loss(yv, torch.sigmoid(net(xv)).cpu().numpy().ravel().astype(np.float64).clip(1e-12, 1 - 1e-12), vd)
                if vl < top - 1e-6:
                    top, top_epoch = vl, epoch
                    top_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
                if epoch - top_epoch >= 15:
                    break
            trials.append({'lr': lr, 'weight_decay': decay, 'best_epoch': top_epoch, 'epochs': epoch,
                           'validation_loss': top, 'hit_cap': epoch == 200 and top_epoch > 185})
            if top < best[0]:
                best = (top, top_state, trials[-1])
    net.load_state_dict(best[1])
    net.eval()
    with torch.no_grad():
        p = torch.sigmoid(net(xs)).cpu().numpy().ravel().astype(np.float64).clip(1e-12, 1 - 1e-12)
    return p, {**best[2], 'trials': trials}


def models_for(group, f, genes):
    out = []
    if group == 'selected':
        for seed in range(3):
            for cond in CONDS:
                for arch in (['relu', 'linear'] if seed == 0 else ['relu']):
                    out.append((f'{arch}_{seed}_{cond}', state(unit(f, arch, seed, cond) / 'selected.pt')[0], seed, True))
    elif group == 'matched':
        for seed in range(3):
            for cond in ['low', 'weighted']:
                for epoch in [100, 400, 800]:
                    out.append((f'matched{epoch}_{seed}_{cond}', state(MS / f'fold{f}/{seed}_{cond}/epoch{epoch}.pt')[0], seed, epoch == 800))
    elif group == 'reference':
        for seed in range(3):
            out.append((f'init_{seed}', init_weights(seed, genes)[0], seed, True))
            for cond in CONDS:
                w = np.load(OUT / f'pca/fold{f}_s{seed}_{cond}.npz')['components'].astype(np.float64)
                out.append((f'pca_{seed}_{cond}', w, seed, seed == 0))
    elif group == 'review':
        for arm in ['pca_init', 'continue']:
            for cond in CONDS:
                w = np.load(OUT / f'models/fold{f}_{arm}_{cond}.npz')['W'].astype(np.float64)
                out.append((f'{arm}_0_{cond}', w, 0, True))
    return out


def main(group, folds):
    m = meta()
    labels, donors = m['celltype.l2'], m['donor']
    for f in folds:
        ix, genes, xg, symbols = fold(f)
        train, val, test = ix['training'], ix['validation'], ix['test']
        x = {k: torch.as_tensor(xg[v].toarray(), device=dev) for k, v in [('t', train), ('v', val), ('s', test)]}
        y, yv, ys = [(labels[v] == TARGET).astype(int) for v in (train, val, test)]
        rows = []
        for name, w, seed, do_mlp in models_for(group, f, len(genes)):
            wt = torch.as_tensor(w, dtype=torch.float32, device=dev)
            z = {k: (v @ wt.T).cpu().numpy().astype(np.float64) for k, v in x.items()}
            keep = z['t'].std(0) > 0
            mu, sd = z['t'][:, keep].mean(0), z['t'][:, keep].std(0)
            zt, zv, zs = [((z[k][:, keep] - mu) / sd).astype(np.float32) for k in 'tvs']
            p, info = logistic(zt, y, zv, yv, donors[val], zs)
            row = {'fold': f, 'group': group, 'model': name, 'seed': seed,
                   'logistic': {'selection': info, 'test': scores(ys, p, donors[test])}}
            if do_mlp:
                p2, info2 = mlp(zt, y, zv, yv, donors[val], zs, seed)
                row['mlp'] = {'selection': info2, 'test': scores(ys, p2, donors[test])}
            rows.append(row)
            ap = np.mean([v['AP'] for v in row['logistic']['test'].values()])
            ap2 = np.mean([v['AP'] for v in row['mlp']['test'].values()]) if do_mlp else float('nan')
            print('D', group, f, name, 'logistic AP %.3f C %g | mlp AP %.3f' % (ap, info['C'], ap2), flush=True)
            save(OUT / f'D_readouts_{group}_fold{f}.json', rows)
        del x
        torch.cuda.empty_cache()
    print('D_DONE', group, folds, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main(sys.argv[1], [int(v) for v in sys.argv[2:]] or [0, 1, 2, 3])
