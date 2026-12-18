"""Fixed-code marker readouts. See PROTOCOL.md; source inputs are read-only."""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4'
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path('/work/rare-cell-study')
REVIEW = ROOT / 'claude_review_20261118'
sys.path.insert(0, str(REVIEW / 'scripts'))
from common import meta, fold, marker_index, GDT, DATA, RAR

HERE = Path(__file__).resolve().parent
OUT = HERE / 'output'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def dmse(y, p, donors, target):
    return float(np.mean([np.mean((y[(donors == d) & target] - p[(donors == d) & target]) ** 2)
                          for d in np.unique(donors[target])]))


def metrics(y, p, donors, target):
    rows = []
    for d in np.unique(donors[target]):
        keep = (donors == d) & target
        a, b = y[keep], p[keep]
        err = b - a
        mse = np.mean(err ** 2, axis=0)
        bias = np.mean(err, axis=0) ** 2
        centered = np.mean((err - err.mean(0)) ** 2, axis=0)
        assert np.allclose(mse, bias + centered, rtol=1e-9, atol=1e-9)
        corr = []
        for j in range(3):
            corr.append(float(np.corrcoef(a[:, j], b[:, j])[0, 1])
                        if min(a[:, j].std(), b[:, j].std()) > 1e-10 else None)
        rows.append({'donor': str(d), 'n': int(keep.sum()), 'mse': mse.tolist(),
                     'bias2': bias.tolist(), 'centered_error': centered.tolist(), 'correlation': corr})
    return {'target_mse': float(np.mean([r['mse'] for r in rows])), 'donors': rows}


def arrays(z, y):
    zm, zs = z['training'].mean(0), z['training'].std(0)
    ym, ys = y['training'].mean(0), y['training'].std(0)
    zs = np.where(zs > 1e-10, zs, 1)
    ys = np.where(ys > 1e-10, ys, 1)
    return {k: (v - zm) / zs for k, v in z.items()}, (y['training'] - ym) / ys, (zm, zs, ym, ys)


def fit_ridge(z, yt, yv, dv, tv, ym, ys):
    x, v = z['training'], z['validation']
    gram, rhs = x.T @ x / len(x), x.T @ yt / len(x)
    trace = []
    best, coef, chosen = float('inf'), None, None
    for alpha in (0., 1e-4, 1e-3, 1e-2, .1, 1., 10.):
        w = np.linalg.pinv(gram, rcond=1e-12) @ rhs if alpha == 0 else np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), rhs)
        score = dmse(yv, (v @ w) * ys + ym, dv, tv)
        trace.append({'alpha': alpha, 'validation_mse': score})
        if score < best:
            best, coef, chosen = score, w.copy(), alpha
    return coef, {'alpha': chosen, 'validation_mse': best, 'trace': trace,
                  'boundary': chosen in (0., 10.)}


def fit_mlp(z, yt, yv, dv, tv, ym, ys, seed):
    torch.manual_seed(seed)
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    net = torch.nn.Sequential(torch.nn.Linear(50, 128), torch.nn.ReLU(),
                              torch.nn.Linear(128, 128), torch.nn.ReLU(), torch.nn.Linear(128, 3)).to(DEVICE)
    initial = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in net.state_dict().values())).hexdigest()
    opt = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=1e-6)
    tx = torch.tensor(z['training'], dtype=torch.float32, device=DEVICE)
    ty = torch.tensor(yt, dtype=torch.float32, device=DEVICE)
    vx = torch.tensor(z['validation'], dtype=torch.float32, device=DEVICE)
    best, state, best_epoch, trace = float('inf'), None, 0, []
    schedule = hashlib.sha256()
    rng = torch.Generator(device='cpu').manual_seed(seed + 19000)
    for epoch in range(1, 151):
        order = torch.randperm(len(tx), generator=rng)
        schedule.update(order.numpy().tobytes())
        net.train()
        for ii in order.split(1024):
            idx = ii.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = ((net(tx[idx]) - ty[idx]) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vp = net(vx).cpu().numpy().astype(float) * ys + ym
        score = dmse(yv, vp, dv, tv)
        trace.append({'epoch': epoch, 'validation_mse': score})
        if score < best:
            best, best_epoch = score, epoch
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= 15:
            break
    net.load_state_dict(state)
    return net, {'seed': seed, 'best_epoch': best_epoch, 'epochs': epoch,
                 'validation_mse': best, 'trace': trace, 'initial_sha256': initial,
                 'schedule_sha256': schedule.hexdigest(), 'epoch_limit': epoch == 150}


def main(folds):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    if DEVICE.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    m = meta()
    for f in folds:
        started = time.monotonic()
        dest = OUT / f'fold{f}'
        dest.mkdir(exist_ok=False)
        ix, _, x, symbols = fold(f)
        mk = marker_index(symbols, GDT)
        d = {k: m['donor'][v] for k, v in ix.items()}
        t = {k: m['celltype.l2'][v] == 'gdT' for k, v in ix.items()}
        for a, b in [('training', 'validation'), ('training', 'test'), ('validation', 'test')]:
            assert not set(ix[a]) & set(ix[b])
            assert not set(d[a]) & set(d[b])
        y = {k: x[v][:, mk].toarray().astype(float) for k, v in ix.items()}
        files = [DATA / 'log_tcells.npz', DATA / 'metadata.npz', RAR / f'fold{f}/split.npz',
                 REVIEW / 'scripts/common.py', HERE / 'PROTOCOL.md', Path(__file__)]
        paths = {(model, cond): REVIEW / 'out' / (f'pca_large/fold{f}_{cond}.npz' if model == 'pca'
                 else f'models_large/fold{f}_relu_{cond}.npz')
                 for model in ['pca', 'relu'] for cond in ['low', 'weighted']}
        files += list(paths.values())
        hashes = {str(p): sha(p) for p in files}
        write(dest / 'BEFORE_FITTING.json', {'utc': datetime.now(timezone.utc).isoformat(),
              'source_hashes': hashes, 'fold': f, 'protocol': str(HERE / 'PROTOCOL.md')})
        np.savez_compressed(dest / 'targets.npz', **{k: v for k, v in y.items()},
                            **{k + '_donors': v for k, v in d.items()},
                            **{k + '_target': v for k, v in t.items()},
                            **{k + '_ids': m['cell_id'][v] for k, v in ix.items()})
        records = []
        mean = y['training'][t['training']].mean(0)
        mean_score = metrics(y['test'], np.broadcast_to(mean, y['test'].shape), d['test'], t['test'])
        for (model, cond), path in paths.items():
            src = np.load(path)
            w = src['components'].astype(float) if model == 'pca' else src['W'].astype(float)
            b = src['mean'].astype(float) - w.T @ (w @ src['mean'].astype(float)) if model == 'pca' else src['b'].astype(float)
            z = {k: np.asarray(x[v] @ w.T) for k, v in ix.items()}
            original = {k: z[k] @ w[:, mk] + b[mk] for k in ix}
            if model == 'relu':
                original = {k: np.maximum(v, 0) for k, v in original.items()}
            zs, yt, (zm, sd, ym, ys) = arrays(z, y)
            name = model + '_' + cond
            predictions = {'original': original['test'], 'original_validation': original['validation']}
            np.savez_compressed(dest / (name + '_codes.npz'), **z, zm=zm, zs=sd, ym=ym, ys=ys)
            rec = {'fold': f, 'model': model, 'condition': cond,
                   'original': metrics(y['test'], original['test'], d['test'], t['test']),
                   'mean_reference': mean_score, 'mlp': []}
            coef, selection = fit_ridge(zs, yt, y['validation'], d['validation'], t['validation'], ym, ys)
            predictions['ridge'] = (zs['test'] @ coef) * ys + ym
            predictions['ridge_validation'] = (zs['validation'] @ coef) * ys + ym
            np.save(dest / (name + '_ridge.npy'), coef)
            rec['ridge'] = {'selection': selection, **metrics(y['test'], predictions['ridge'], d['test'], t['test'])}
            for seed in (0, 1, 2):
                net, selected = fit_mlp(zs, yt, y['validation'], d['validation'], t['validation'], ym, ys, seed)
                torch.save(net.cpu().state_dict(), dest / f'{name}_mlp{seed}.pt')
                net.to(DEVICE).eval()
                with torch.no_grad():
                    for part in ['test', 'validation']:
                        pp = net(torch.tensor(zs[part], dtype=torch.float32, device=DEVICE)).cpu().numpy().astype(float) * ys + ym
                        predictions[f'mlp{seed}' + ('_validation' if part == 'validation' else '')] = pp
                rec['mlp'].append({'selection': selected, **metrics(y['test'], predictions[f'mlp{seed}'], d['test'], t['test'])})
                print('FIT', f, name, seed, selected['best_epoch'], rec['mlp'][-1]['target_mse'], flush=True)
            np.savez_compressed(dest / (name + '_predictions.npz'), **predictions)
            records.append(rec)
            write(dest / 'RESULTS.json', records)
        assert all(sha(p) == h for p, h in hashes.items())
        write(dest / 'AUDIT.json', {'status': 'passed', 'unchanged_inputs': hashes,
              'donors': {k: np.unique(v).tolist() for k, v in d.items()},
              'cells': {k: len(v) for k, v in ix.items()}, 'seconds': time.monotonic() - started,
              'device': str(DEVICE), 'torch': torch.__version__, 'numpy': np.__version__})
        print('FOLD_DONE', f, time.monotonic() - started, flush=True)


if __name__ == '__main__':
    args = argparse.ArgumentParser()
    args.add_argument('fold', type=int, nargs='+')
    with threadpool_limits(4):
        main(args.parse_args().fold)
