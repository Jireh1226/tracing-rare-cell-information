"""Step 1. Remove each marker's direct input from the 16 saved codes and refit ridge readouts from scratch.

See step1_marker_input/PROTOCOL_STEP1.md. Inputs are read-only; writes only under step1_marker_input/output.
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
from sklearn.metrics import roc_auc_score

ROOT = Path('/work/rare-cell-study')
REVIEW = ROOT / 'claude_review_20261118'
DC = ROOT / 'reproduction_20261118/decoder_completion_2026-11-19'
HERE = ROOT / 'robustness_extension_2026-11-19'
OUT = HERE / 'step1_marker_input/output'
sys.path.insert(0, str(REVIEW / 'scripts'))
from common import meta, fold, marker_index, GDT, DATA, RAR  # noqa: E402

ALPHAS = (0., 1e-4, 1e-3, 1e-2, .1, 1., 10.)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, allow_nan=False) + '\n')


def dmse(y, p, donors, target):
    """The existing selection criterion: target-cell MSE, equal weight per donor."""
    return float(np.mean([np.mean((y[(donors == d) & target] - p[(donors == d) & target]) ** 2)
                          for d in np.unique(donors[target])]))


def arrays(z, y):
    zm, zs = z['training'].mean(0), z['training'].std(0)
    ym, ys = y['training'].mean(0), y['training'].std(0)
    zs = np.where(zs > 1e-10, zs, 1)
    ys = np.where(ys > 1e-10, ys, 1)
    return {k: (v - zm) / zs for k, v in z.items()}, (y['training'] - ym) / ys, ym, ys


def fit_ridge(z, yt, yv, dv, tv, ym, ys):
    """Same solver, penalties and selection as decoder_completion/run_completion.py."""
    x, v = z['training'], z['validation']
    gram, rhs = x.T @ x / len(x), x.T @ yt / len(x)
    trace, best, coef, chosen = [], float('inf'), None, None
    for alpha in ALPHAS:
        w = np.linalg.pinv(gram, rcond=1e-12) @ rhs if alpha == 0 else np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), rhs)
        score = dmse(yv, (v @ w) * ys + ym, dv, tv)
        trace.append({'alpha': alpha, 'validation_mse': score})
        if score < best:
            best, coef, chosen = score, w.copy(), alpha
    return coef, {'alpha': chosen, 'validation_mse': best, 'trace': trace, 'boundary': chosen in (0., 10.)}


def one(a, b, refs):
    err = b - a
    mse, bias2, cen = float(np.mean(err ** 2)), float(np.mean(err) ** 2), float(np.mean((err - err.mean()) ** 2))
    assert abs(mse - bias2 - cen) < 1e-9 * max(1., mse)
    corr = float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and min(a.std(), b.std()) > 1e-10 else None
    out = {'n': int(len(a)), 'mse': mse, 'offset2': bias2, 'centered_error': cen, 'correlation': corr,
           'measured_mean': float(a.mean()), 'predicted_mean': float(b.mean()), 'measured_variance': float(a.var())}
    for name, r in refs.items():
        out['reference_mse_' + name] = float(np.mean((r - a) ** 2))
    return out


def marker_metrics(y, p, donors, target, ref_all, ref_detected):
    """Per-donor metrics for one marker on target cells: all cells, detection, and detected cells only."""
    rows = []
    for d in np.unique(donors[target]):
        k = (donors == d) & target
        a, b = y[k], p[k]
        det = a > 0
        r = {'donor': str(d), **one(a, b, {'target_mean': ref_all}), 'n_detected': int(det.sum()), 'detection_rate': float(det.mean()),
             'detection_auc': float(roc_auc_score(det, b)) if 0 < det.sum() < len(det) else None,
             'detected_only': one(a[det], b[det], {'target_mean': ref_all, 'detected_target_mean': ref_detected}) if det.sum() >= 3 else None}
        rows.append(r)

    def avg(get):
        v = [get(r) for r in rows]
        v = [x for x in v if x is not None]
        return float(np.mean(v)) if v else None
    summary = {k: avg(lambda r, k=k: r[k]) for k in ['mse', 'offset2', 'centered_error', 'correlation', 'detection_auc', 'detection_rate', 'reference_mse_target_mean', 'measured_variance']}
    for k in ['mse', 'offset2', 'centered_error', 'correlation', 'reference_mse_target_mean', 'reference_mse_detected_target_mean']:
        summary['detected_' + k] = avg(lambda r, k=k: r['detected_only'][k] if r['detected_only'] else None)
    return {'summary': summary, 'donors': rows}


def main(folds):
    OUT.mkdir(parents=True, exist_ok=True)
    m = meta()
    protocol = HERE / 'step1_marker_input/PROTOCOL_STEP1.md'
    for f in folds:
        started = time.monotonic()
        dest = OUT / f'fold{f}'
        dest.mkdir(exist_ok=False)
        ix, _, x, symbols = fold(f)
        mk = marker_index(symbols, GDT)
        d = {k: m['donor'][v] for k, v in ix.items()}
        t = {k: m['celltype.l2'][v] == 'gdT' for k, v in ix.items()}
        for a, b in [('training', 'validation'), ('training', 'test'), ('validation', 'test')]:
            assert not set(ix[a]) & set(ix[b]) and not set(d[a]) & set(d[b])
        xs = {k: x[v].tocsc() for k, v in ix.items()}                       # the matrix that enters the encoder
        y = {k: xs[k][:, mk].toarray().astype(float) for k in ix}           # marker inputs = prediction targets
        paths = {(model, cond): REVIEW / 'out' / (f'pca_large/fold{f}_{cond}.npz' if model == 'pca' else f'models_large/fold{f}_relu_{cond}.npz')
                 for model in ['pca', 'relu'] for cond in ['low', 'weighted']}
        files = [DATA / 'log_tcells.npz', DATA / 'metadata.npz', RAR / f'fold{f}/split.npz', REVIEW / 'scripts/common.py',
                 protocol, Path(__file__)] + list(paths.values())
        hashes = {str(p): sha(p) for p in files}
        write(dest / 'BEFORE_FITTING.json', {'utc': datetime.now(timezone.utc).isoformat(), 'fold': f, 'source_hashes': hashes})
        saved = {(r['model'], r['condition']): r for r in json.loads((DC / f'output/fold{f}/RESULTS.json').read_text())}
        tr_t = t['training']
        ref_all = y['training'][tr_t].mean(0)
        ref_det = np.array([y['training'][tr_t][:, j][y['training'][tr_t][:, j] > 0].mean() for j in range(3)])
        records = []
        for (model, cond), path in paths.items():
            name = model + '_' + cond
            src = np.load(path)
            w = src['components'].astype(float) if model == 'pca' else src['W'].astype(float)
            b = src['mean'].astype(float) - w.T @ (w @ src['mean'].astype(float)) if model == 'pca' else src['b'].astype(float)
            z = {k: np.asarray(xs[k] @ w.T) for k in ix}
            checks = {}
            # 1. recomputed code equals the code saved by the decoder-completion run
            old = np.load(DC / f'output/fold{f}/{name}_codes.npz')
            checks['max_abs_code_difference_from_saved'] = float(max(np.max(np.abs(z[k] - old[k])) for k in ix))
            assert checks['max_abs_code_difference_from_saved'] < 1e-9
            # 2. original decoder through this code reproduces the saved marker MSE
            orig = z['test'] @ w[:, mk] + b[mk]
            if model == 'relu':
                orig = np.maximum(orig, 0)
            checks['original_decoder_target_mse'] = dmse(y['test'], orig, d['test'], t['test'])
            assert abs(checks['original_decoder_target_mse'] - saved[(model, cond)]['original']['target_mse']) < 1e-9
            # 3. the removal identity against the actual encoder with the gene's input set to zero
            removed, worst, scale = {}, 0., float(max(np.max(np.abs(v)) for v in z.values()))
            for j in range(3):
                removed[j] = {k: z[k] - y[k][:, [j]] * w[:, mk[j]][None, :] for k in ix}
                for k in ix:
                    xz = xs[k].copy()
                    xz.data[xz.indptr[mk[j]]:xz.indptr[mk[j] + 1]] = 0
                    worst = max(worst, float(np.max(np.abs(np.asarray(xz @ w.T) - removed[j][k]))))
            checks['max_abs_identity_error'] = worst
            checks['max_abs_code_value'] = scale
            assert worst < 1e-8 * max(1., scale), worst
            removed['all'] = {k: z[k] - y[k] @ w[:, mk].T for k in ix}
            # 4. the intact joint three-marker ridge reproduces the saved ridge result
            zs_, yt, ym, ys = arrays(z, y)
            coef, sel = fit_ridge(zs_, yt, y['validation'], d['validation'], t['validation'], ym, ys)
            joint = (zs_['test'] @ coef) * ys + ym
            checks['joint_ridge_target_mse'] = dmse(y['test'], joint, d['test'], t['test'])
            checks['joint_ridge_alpha'] = sel['alpha']
            assert abs(checks['joint_ridge_target_mse'] - saved[(model, cond)]['ridge']['target_mse']) < 1e-8
            assert sel['alpha'] == saved[(model, cond)]['ridge']['selection']['alpha']
            rec = {'fold': f, 'model': model, 'condition': cond, 'checks': checks, 'markers': {}}
            preds = {'joint_intact': joint}
            for j, gene in enumerate(GDT):
                yj = {k: y[k][:, [j]] for k in ix}
                arms = {'intact': z, 'removed_own': removed[j], 'removed_all_three': removed['all']}
                out = {'column_norm': float(np.linalg.norm(w[:, mk[j]])), 'arms': {}}
                for arm, code in arms.items():
                    zz, yt1, ym1, ys1 = arrays(code, yj)
                    c1, s1 = fit_ridge(zz, yt1, yj['validation'], d['validation'], t['validation'], ym1, ys1)
                    p = ((zz['test'] @ c1) * ys1 + ym1).ravel()
                    preds[f'{gene}_{arm}'] = p
                    preds[f'{gene}_{arm}_validation'] = ((zz['validation'] @ c1) * ys1 + ym1).ravel()
                    out['arms'][arm] = {'selection': s1, **marker_metrics(y['test'][:, j], p, d['test'], t['test'], ref_all[j], ref_det[j])}
                out['arms']['joint_intact'] = marker_metrics(y['test'][:, j], joint[:, j], d['test'], t['test'], ref_all[j], ref_det[j])
                const = np.full(len(y['test']), ref_all[j])
                out['arms']['target_mean_reference'] = marker_metrics(y['test'][:, j], const, d['test'], t['test'], ref_all[j], ref_det[j])
                out['arms']['original_decoder'] = marker_metrics(y['test'][:, j], orig[:, j], d['test'], t['test'], ref_all[j], ref_det[j])
                rec['markers'][gene] = out
                a = out['arms']
                print('S1', f, name, gene, 'corr intact %.3f own-removed %.3f all-removed %.3f | mse %.2f %.2f %.2f ref %.2f | auc %.3f %.3f %.3f' % (
                    a['intact']['summary']['correlation'], a['removed_own']['summary']['correlation'], a['removed_all_three']['summary']['correlation'],
                    a['intact']['summary']['mse'], a['removed_own']['summary']['mse'], a['removed_all_three']['summary']['mse'], a['intact']['summary']['reference_mse_target_mean'],
                    a['intact']['summary']['detection_auc'], a['removed_own']['summary']['detection_auc'], a['removed_all_three']['summary']['detection_auc']), flush=True)
            np.savez_compressed(dest / f'{name}_predictions.npz', **preds)
            records.append(rec)
            write(dest / 'RESULTS.json', records)
        np.savez_compressed(dest / 'targets.npz', test=y['test'], test_donors=d['test'], test_target=t['test'], test_ids=m['cell_id'][ix['test']],
                            validation=y['validation'], validation_donors=d['validation'], validation_target=t['validation'],
                            reference_target_mean=ref_all, reference_detected_target_mean=ref_det)
        assert all(sha(p) == h for p, h in hashes.items())
        import sklearn
        import scipy
        write(dest / 'AUDIT.json', {'status': 'passed', 'unchanged_inputs': hashes, 'donors': {k: np.unique(v).tolist() for k, v in d.items()},
              'cells': {k: int(len(v)) for k, v in ix.items()}, 'target_cells': {k: int(v.sum()) for k, v in t.items()},
              'seconds': time.monotonic() - started, 'numpy': np.__version__, 'sklearn': sklearn.__version__, 'scipy': scipy.__version__,
              'ridge_fits': {'removed_own': 12, 'matched_intact': 12, 'removed_all_three': 12, 'joint_reproduction': 4}})
        print('S1_FOLD_DONE', f, round(time.monotonic() - started), flush=True)


if __name__ == '__main__':
    main([int(v) for v in sys.argv[1:]] or [0, 1, 2, 3])
