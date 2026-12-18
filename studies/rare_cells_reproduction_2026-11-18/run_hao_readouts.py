"""Donor-separated expression/PCA readouts. Selection never reads test labels."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import warnings
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'output/hao'
PAIRS = [('P1', 'P2'), ('P3', 'P4'), ('P5', 'P6'), ('P7', 'P8')]
TARGETS = ['MAIT', 'gdT']

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')

def macro_loss(y, p, donors):
    return float(np.mean([log_loss(y[donors == d], p[donors == d], labels=[0, 1])
                          for d in np.unique(donors)]))

def sampling_weights(y, prevalence):
    q = np.mean(y)
    assert 0 < q < 1 and 0 < prevalence < 1
    w = np.where(y, prevalence/q, (1-prevalence)/(1-q))
    assert np.isclose(w.mean(), 1)
    return w.astype(np.float32)

def draw_labels(rows, labels, donors, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for mask, count in [(labels == 'MAIT', 100), (labels == 'gdT', 100),
                        (~np.isin(labels, TARGETS), 300)]:
        eligible = rows[mask[rows]]
        ds, ns = np.unique(donors[eligible], return_counts=True)
        ideal = count * ns / ns.sum()
        quotas = np.floor(ideal).astype(int)
        for j in np.argsort(-(ideal-quotas), kind='stable')[:count-quotas.sum()]:
            quotas[j] += 1
        for d, n in zip(ds, quotas):
            pool = eligible[donors[eligible] == d]
            assert len(pool) >= n
            chosen.extend(rng.choice(pool, n, replace=False).tolist())
    result = np.sort(chosen)
    assert len(result) == len(np.unique(result)) == 500
    return result

def fit_logistic(x, y, w, xv, yv, vd):
    records, candidates = [], []
    def fit(c):
        for steps in [2000, 10000]:
            model = LogisticRegression(C=c, tol=1e-7, max_iter=steps, solver='lbfgs')
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter('always', ConvergenceWarning)
                model.fit(x, y, sample_weight=w)
            failed = any(issubclass(v.category, ConvergenceWarning) for v in ws)
            entry = {'C': c, 'max_iter': steps, 'n_iter': int(model.n_iter_[0]),
                     'converged': not failed,
                     'warnings': [str(v.message) for v in ws]}
            p = model.predict_proba(xv)[:, 1]
            entry['validation_loss'] = macro_loss(yv, p, vd)
            records.append(entry)
            if not failed:
                candidates.append((entry['validation_loss'], c, model))
                return
    grid = [0.001, 0.01, 0.1, 1., 10., 100.]
    for c in grid:
        fit(c)
    for _ in range(2):
        assert candidates, 'No converged logistic candidate'
        best = min(candidates, key=lambda z: (z[0], z[1]))
        if best[1] == min(grid):
            c = min(grid)/10
        elif best[1] == max(grid):
            c = max(grid)*10
        else:
            break
        grid.append(c)
        fit(c)
    best = min(candidates, key=lambda z: (z[0], z[1]))
    return best[2], {'selected_C': best[1], 'validation_loss': best[0],
                     'boundary_after_extension': best[1] in [min(grid), max(grid)],
                     'trials': records}

@torch.no_grad()
def predict_nn(model, x):
    return np.concatenate([torch.sigmoid(model(torch.as_tensor(
        x[i:i+2048], device='cuda'))).cpu().numpy().ravel()
        for i in range(0, len(x), 2048)])

def fit_nn(x, y, w, xv, yv, vd, seed):
    records, candidates = [], []
    xt = torch.as_tensor(x, device='cuda')
    yt = torch.as_tensor(y.astype(np.float32)[:, None], device='cuda')
    wt = torch.as_tensor(w[:, None], device='cuda')
    def fit(lr, decay):
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 1)).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=decay)
        best_loss, best_epoch, state = np.inf, 0, None
        curve = []
        for epoch in range(1, 401):
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = (nn.functional.binary_cross_entropy_with_logits(model(xt), yt,
                    reduction='none') * wt).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite neural training loss')
            loss.backward()
            grad = float(torch.sqrt(sum((p.grad**2).sum() for p in model.parameters())).item())
            opt.step()
            if epoch % 10 == 0 or epoch == 1:
                model.eval()
                vl = macro_loss(yv, predict_nn(model, xv), vd)
                curve.append({'epoch': epoch, 'train_loss': float(loss.item()),
                              'validation_loss': vl, 'gradient_norm': grad})
                if vl < best_loss - 1e-8:
                    best_loss, best_epoch = vl, epoch
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if epoch >= 60 and epoch-best_epoch >= 40:
                    break
        assert state is not None
        entry = {'learning_rate': lr, 'weight_decay': decay, 'best_epoch': best_epoch,
                 'epochs': epoch, 'validation_loss': best_loss, 'curve': curve,
                 'iteration_cap': epoch == 400}
        records.append(entry)
        candidates.append((best_loss, -decay, lr, state))
    rates = [0.0003, 0.001, 0.003]
    for lr in rates:
        for decay in [0., 0.001]:
            fit(lr, decay)
    best = min(candidates, key=lambda z: z[:3])
    if best[2] in [min(rates), max(rates)]:
        lr = min(rates)/3 if best[2] == min(rates) else max(rates)*3
        rates.append(lr)
        for decay in [0., 0.001]:
            fit(lr, decay)
    best = min(candidates, key=lambda z: z[:3])
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 1)).cuda()
    model.load_state_dict(best[3]); model.eval()
    return model, {'selected_learning_rate': best[2], 'selected_weight_decay': -best[1],
                   'validation_loss': best[0], 'trials': records,
                   'boundary_after_extension': best[2] in [min(rates), max(rates)]}

def test_scores(y, p, donors):
    return {d: {'AP': float(average_precision_score(y[donors == d], p[donors == d])),
                'log_loss': float(log_loss(y[donors == d], p[donors == d], labels=[0, 1])),
                'n': int((donors == d).sum()), 'positive': int(y[donors == d].sum())}
            for d in np.unique(donors)}

def run_fold(fold):
    out = DATA / f'readouts_fold{fold}'
    out.mkdir(exist_ok=True)
    if (out / 'LOCK.json').exists():
        raise RuntimeError('Run already started; do not overwrite')
    assert json.loads((DATA / 'DATA_AUDIT.json').read_text())['status'] == 'passed'
    save(out/'LOCK.json', {'utc': datetime.now(timezone.utc).isoformat(),
                           'script_sha256': digest(__file__),
                           'protocol_sha256': digest(ROOT/'HAO_EXPERIMENT_PROTOCOL.md'),
                           'data_audit_sha256': digest(DATA/'DATA_AUDIT.json'),
                           'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0)})
    meta = np.load(DATA/'metadata.npz')
    labels, donors = meta['celltype.l2'], meta['donor']
    x = sparse.load_npz(DATA/'log_tcells.npz')
    test = np.flatnonzero(np.isin(donors, PAIRS[fold]))
    val = np.flatnonzero(np.isin(donors, PAIRS[(fold+1) % 4]))
    train = np.flatnonzero(~np.isin(donors, PAIRS[fold] + PAIRS[(fold+1) % 4]))
    assert not set(donors[train]) & set(donors[test])
    assert not set(donors[train]) & set(donors[val])
    rows = []
    for seed in range(3):
        probe = draw_labels(train, labels, donors, seed)
        rep = np.setdiff1d(train, probe)
        assert len(np.intersect1d(probe, rep)) == 0
        genes = np.flatnonzero(np.asarray((x[rep] > 0).sum(0)).ravel() >= 3)
        np.savez_compressed(out/f'split_seed{seed}.npz',
            representation_cells=meta['cell_id'][rep], classifier_cells=meta['cell_id'][probe],
            validation_cells=meta['cell_id'][val], test_cells=meta['cell_id'][test],
            genes=meta['gene_id'][genes])
        fitx = x[rep][:, genes].toarray()
        print('PCA_START', fold, seed, fitx.shape, flush=True)
        start = time.monotonic()
        pca = PCA(n_components=50, svd_solver='randomized', iterated_power=7, random_state=seed)
        pca.fit(fitx)
        del fitx
        np.savez_compressed(out/f'pca_seed{seed}.npz', components=pca.components_,
                            mean=pca.mean_, variance=pca.explained_variance_ratio_)
        print('PCA_DONE', fold, seed, time.monotonic()-start, flush=True)
        raw_p = x[probe][:, genes].toarray()
        raw_v = x[val][:, genes].toarray()
        raw_t = x[test][:, genes].toarray()
        representations = {'expression': (raw_p, raw_v, raw_t)}
        zp, zv, zt = pca.transform(raw_p), pca.transform(raw_v), pca.transform(raw_t)
        for width in [20, 50]:
            representations[f'PCA{width}'] = (zp[:, :width], zv[:, :width], zt[:, :width])
        for name, (xp, xv, xt) in representations.items():
            variable = xp.var(0) > 0
            scaler = StandardScaler().fit(xp[:, variable])
            a, b, c = [np.ascontiguousarray(scaler.transform(v[:, variable]), dtype=np.float32)
                       for v in [xp, xv, xt]]
            np.savez_compressed(out/f'scale_{seed}_{name}.npz', variable=variable,
                                mean=scaler.mean_, scale=scaler.scale_)
            for target in TARGETS:
                y = (labels[probe] == target).astype(int)
                yv = (labels[val] == target).astype(int)
                w = sampling_weights(y, np.mean(labels[train] == target))
                for family in ['logistic', 'MLP']:
                    print('FIT', fold, seed, name, target, family, flush=True)
                    if family == 'logistic':
                        model, details = fit_logistic(a, y, w, b, yv, donors[val])
                        np.savez_compressed(out/f'model_{seed}_{name}_{target}_{family}.npz',
                                           coef=model.coef_, intercept=model.intercept_)
                    else:
                        model, details = fit_nn(a, y, w, b, yv, donors[val], seed)
                        torch.save(model.state_dict(), out/f'model_{seed}_{name}_{target}_{family}.pt')
                    # Selection is completely finished before test prediction/scoring.
                    stem = f'{seed}_{name}_{target}_{family}'
                    save(out/f'selection_{stem}.json', details)
                    p = model.predict_proba(c)[:, 1] if family == 'logistic' else predict_nn(model, c)
                    yt = (labels[test] == target).astype(int)
                    np.savez_compressed(out/f'predictions_{stem}.npz',
                                        cell_id=meta['cell_id'][test], donor=donors[test], y=yt, p=p)
                    row = {'fold': fold, 'seed': seed, 'representation': name,
                           'target': target, 'family': family,
                           'test': test_scores(yt, p, donors[test]),
                           'validation_loss': details['validation_loss']}
                    rows.append(row)
                    save(out/'PROGRESS.json', rows)
                    print('DONE', json.dumps(row), flush=True)
                    del model
            del a, b, c
        del representations, raw_p, raw_v, raw_t, zp, zv, zt
    save(out/'RESULTS.json', rows)
    print('FOLD_COMPLETE', fold, flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folds', type=int, nargs='+', required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    with threadpool_limits(4):
        for fold in args.folds:
            run_fold(fold)
