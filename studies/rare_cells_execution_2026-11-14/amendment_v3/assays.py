"""Fixed-code assays. No AE fitting, test calibration, or outcome selection."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'amendment_v2'))
from common import digest, guard, now, save
from decoder_controls import affine_fit


def donor_weights(donors):
    _, inverse, counts = np.unique(donors, return_inverse=True, return_counts=True)
    w = 1. / counts[inverse]
    return w / w.sum()


def decomposition(y, p):
    bias2 = np.square(p.mean(0) - y.mean(0))
    vp, vy = p.var(0), y.var(0)
    cov = ((p-p.mean(0))*(y-y.mean(0))).mean(0)
    mse = np.square(p-y).mean(0)
    np.testing.assert_allclose(mse, bias2+vp+vy-2*cov, atol=1e-9, rtol=1e-9)
    return mse, bias2, vp, vy, cov


def quadratic(z, y, w):
    """Error of one response, with z including an intercept."""
    w = w / w.sum()
    return (z.T @ (w[:, None]*z), z.T @ (w*y), float(w @ (y*y)))


def value(q, beta):
    H, h, c = q
    return float(beta @ H @ beta - 2*h @ beta + c)


def minimax(qt, qb, reference, scale):
    """Minimize max normalized excess; numerical primal/dual certificate.

    Full-rank positive definite quadratic inner problems only. Any failure is
    explicit, not a spurious impossibility result. No regularization changes
    the affine family. Bisection maximizes the concave scalar dual.
    """
    qs = [(q[0]/s, q[1]/s, (q[2]-r)/s)
          for q, r, s in zip((qt, qb), reference, scale)]

    def inner(lam):
        H, h, c = [lam*a+(1-lam)*b for a, b in zip(*qs)]
        eig = np.linalg.eigvalsh(H)
        if eig[0] <= 1e-12*eig[-1]:
            raise ArithmeticError('Ill-conditioned oracle quadratic; no certificate')
        beta = np.linalg.solve(H, h)
        e = np.array([value(q, beta) for q in qs])
        residual = H @ beta-h
        # Conservative numerical stationarity correction for the computed H.
        correction = float(residual@residual/eig[0])
        dual = float(lam*e[0]+(1-lam)*e[1]-correction)
        return beta, e, dual, float(eig[-1]/eig[0])

    b0, e0, l0, c0 = inner(0.)
    b1, e1, l1, c1 = inner(1.)
    if e0[0]-e0[1] <= 0:
        lam, beta, e, lower, condition = 0., b0, e0, l0, c0
    elif e1[0]-e1[1] >= 0:
        lam, beta, e, lower, condition = 1., b1, e1, l1, c1
    else:
        lo, hi = 0., 1.
        for _ in range(65):
            lam = (lo+hi)/2
            beta, e, lower, condition = inner(lam)
            if e[0]-e[1] > 0:
                lo = lam
            else:
                hi = lam
        lam = (lo+hi)/2
        beta, e, lower, condition = inner(lam)
    upper = float(e.max())
    gap = upper-lower
    if not (-1e-9 <= gap <= 1e-7):
        raise ArithmeticError(f'Uncertified duality gap {gap}')
    return beta, dict(lower=lower, upper=upper, gap=gap, lam=lam,
                      condition_number=condition, excess_target=float(e[0]),
                      excess_background=float(e[1]))


def original(z, W, b, markers, model):
    p = z @ W[:, markers]+b[markers]
    return np.maximum(p, 0) if model == 'relu' else p


def main(root, fold):
    out = root/f'amendment_v3/fold_{fold}'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'SUMMARY.json').exists():
        raise RuntimeError('Preserve completed assays')
    (out/'coefficients').mkdir(exist_ok=True)
    spec = root/'amendment_v3/SPEC.md'
    save(out/'START.json', dict(utc=now(), spec_sha256=digest(spec),
         script_sha256=digest(__file__), status='running'))
    obs = pd.read_csv(root/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    labels, donors = obs.AuthorCellType.to_numpy(), obs.donor_id.to_numpy()
    folder = root/f'data/processed/fold_{fold}'
    x = sparse.load_npz(folder/'expression_log1p.npz').astype(float)
    parts = np.load(folder/'partitions.npz')
    meta = json.loads((folder/'manifest.json').read_text())
    markers = np.array(meta['panel_local']['cDC2'])
    genes = pd.read_csv(folder/'genes.csv', index_col=0)
    all_fits = []
    for path in ['results/main_fits_v1/SUMMARY.json', 'amendment_v2/zero/SUMMARY.json']:
        all_fits += json.loads((root/path).read_text())['fits']
    fits = [f for f in all_fits if f['fold']==fold and f['width']==8]
    assert len(fits)==40
    test = parts['test']
    yt = x[test][:, markers].toarray()
    target_test = labels[test]=='cDC2'
    records, oracle_records, audits = [], [], []
    started = time.monotonic()
    input_hashes = {str(p.relative_to(root)):digest(p) for p in
        [folder/'manifest.json',folder/'partitions.npz',folder/'expression_log1p.npz',folder/'genes.csv']}
    for fit in fits:
        seed, model, condition = fit['seed'], fit['model'], fit['condition']
        samples = np.load(folder/f'samples_seed_{seed}.npz')
        rows = samples['low']
        target = labels[rows]=='cDC2'
        rare_rows = rows[target]
        assert len(rare_rows)==100 and not np.isin(rows,test).any()
        weights = donor_weights(donors[rare_rows])
        y = x[rows][:, markers].toarray()
        yr = y[target]
        mean = weights @ yr
        if condition == 'zero':
            ae_rows = np.load(root/f'amendment_v2/zero/f{fold}_s{seed}_samples.npz')['zero']
        else:
            ae_rows = samples[condition]
        for epoch in [200,400]:
            checkpoint = root/fit['run']/f'checkpoint_{epoch:04d}.npz'
            before = digest(checkpoint)
            a = np.load(checkpoint)
            W, b = a['W'].astype(float), a['b'].astype(float)
            z, zt = x[rows] @ W.T, x[test] @ W.T
            zr = z[target]
            coef, bias, info = affine_fit(zr, yr, weights)
            po, pot = original(z,W,b,markers,model), original(zt,W,b,markers,model)
            scalar_coef, scalar_bias = [], []
            for j in range(len(markers)):
                c, intercept, _ = affine_fit(po[target,j:j+1],yr[:,j:j+1],weights)
                scalar_coef.append(float(c[0,0])); scalar_bias.append(float(intercept[0]))
            pred = {'original':pot, 'mean':np.broadcast_to(mean,yt.shape),
                    'conditional_affine':zt@coef+bias,
                    'conditional_clipped':np.maximum(zt@coef+bias,0),
                    'scalar_calibrated':pot*np.array(scalar_coef)+np.array(scalar_bias)}
            identity = dict(fold=fold,seed=seed,width=8,model=model,condition=condition,epoch=epoch)
            for donor in meta['test_donors']:
                mask = target_test & (donors[test]==donor)
                for j, marker in enumerate(markers):
                    for subset in ['all_target','observed_positive']:
                        use = mask & ((yt[:,j]>0) if subset=='observed_positive' else True)
                        if use.sum()<5:
                            continue
                        truth = yt[use,j:j+1]
                        ref = float(np.square(truth-mean[j]).mean())
                        for decoder, values in pred.items():
                            mse, bias2, vp, vy, cov = decomposition(truth, values[use,j:j+1])
                            records.append(identity|dict(donor=donor,gene=str(genes.gene_symbols.iloc[marker]),
                                gene_id=str(genes.index[marker]),subset=subset,n=int(use.sum()),decoder=decoder,
                                mse=float(mse[0]),mean_mse=ref,skill=1-float(mse[0])/ref if ref>0 else np.nan,
                                bias_squared=float(bias2[0]),prediction_variance=float(vp[0]),
                                truth_variance=float(vy[0]),covariance=float(cov[0])))
            # Standardization is training-only and changes no affine capacity.
            zm, zs = z.mean(0), z.std(0)
            assert (zs>0).all()
            zz = np.column_stack([(z-zm)/zs,np.ones(len(z))])
            zzt = np.column_stack([(zt-zm)/zs,np.ones(len(zt))])
            group_weights = [donor_weights(donors[rows][m]) for m in [target,~target]]
            test_weights = [donor_weights(donors[test][m]) for m in [target_test,~target_test]]
            train_coefs, oracle_coefs = [], []
            for j, marker in enumerate(markers):
                train_quads = [quadratic(zz[m],y[m,j],w) for m,w in zip([target,~target],group_weights)]
                test_quads = [quadratic(zzt[m],yt[m,j],w) for m,w in zip([target_test,~target_test],test_weights)]
                scales = [float(np.average(np.square(y[m,j]-np.average(y[m,j],weights=w)),weights=w))
                          for m,w in zip([target,~target],group_weights)]
                assert min(scales)>1e-12
                train_ref = [float(np.average(np.square(po[m,j]-y[m,j]),weights=w))
                             for m,w in zip([target,~target],group_weights)]
                test_ref = [float(np.average(np.square(pot[m,j]-yt[m,j]),weights=w))
                            for m,w in zip([target_test,~target_test],test_weights)]
                for source, quads, refs in [('training_fit',train_quads,train_ref),('evaluation_oracle',test_quads,test_ref)]:
                    beta, cert = minimax(*quads,refs,scales)
                    if model=='linear':
                        assert cert['lower']<1e-7, 'Original affine decoder is feasible'
                    eval_mse = [value(q,beta) for q in test_quads]
                    direct = [float(np.average(np.square(zzt[m]@beta-yt[m,j]),weights=w))
                              for m,w in zip([target_test,~target_test],test_weights)]
                    np.testing.assert_allclose(eval_mse,direct,atol=1e-8,rtol=1e-8)
                    oracle_records.append(identity|dict(gene=str(genes.gene_symbols.iloc[marker]),
                        gene_id=str(genes.index[marker]),source=source,**cert,
                        heldout_target_mse=eval_mse[0],heldout_background_mse=eval_mse[1],
                        original_target_mse=test_ref[0],original_background_mse=test_ref[1],
                        scale_target=scales[0],scale_background=scales[1]))
                    (train_coefs if source=='training_fit' else oracle_coefs).append(beta)
            name=f'f{fold}_s{seed}_{condition}_{model}_e{epoch}'
            coeffile=out/'coefficients'/f'{name}.npz'
            np.savez_compressed(coeffile,coef=coef,intercept=bias,mean=mean,markers=markers,
                scalar_coef=scalar_coef,scalar_bias=scalar_bias,training_rows=rows,
                conditional_rows=rare_rows,conditional_weights=weights,
                train_minimax=train_coefs,evaluation_oracle=oracle_coefs,zmean=zm,zscale=zs)
            assert before==digest(checkpoint)
            audits.append(identity|info|dict(checkpoint=str(checkpoint.relative_to(root)),checkpoint_sha256=before,
                coefficient_sha256=digest(coeffile),ae_overlap=int(np.isin(rare_rows,ae_rows).sum()),
                training_donor_counts=pd.Series(donors[rare_rows]).value_counts().to_dict()))
            print(json.dumps(identity|{'status':'assayed'}),flush=True)
    pd.DataFrame(records).to_csv(out/'conditional.csv',index=False)
    pd.DataFrame(oracle_records).to_csv(out/'affine_capacity.csv',index=False)
    save(out/'audit.json',audits)
    assert all(digest(root/p)==v for p,v in input_hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),seconds=time.monotonic()-started,
        checkpoint_codes=len(audits),conditional_rows=len(records),oracle_rows=len(oracle_records),
        input_hashes=input_hashes,spec_sha256=digest(spec),script_sha256=digest(__file__)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=range(3),required=True);a=p.parse_args()
    with threadpool_limits(limits=2):main(guard(a.root),a.fold)
