"""Fixed-encoder readout-budget sensitivity, preserving original assay assignments."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from channel_core import sources, fit_within, metric, reassign
from run_channels import model_entries
from readout_geometry import basis, donor_weights
from common import guard, digest, save, now

COHORTS = ['n100', 'n250', 'n500', 'control100_r0', 'control100_r1', 'control100_r2']
METRICS = ['mse', 'bias_squared', 'variation_skill', 'centered_r2', 'covariance_sum', 'prediction_variance_sum']


def assignments(values, groups, fold, seed, j, cohort, old):
    if cohort == 'n100':
        return old[f'j{j}_role0']
    ans = []
    for rep in range(10):
        rng = np.random.default_rng(np.random.SeedSequence([92271, fold, seed, j, COHORTS.index(cohort), rep]))
        _, ix = reassign(values, groups, rng)
        ans.append(ix)
    return np.asarray(ans, dtype=np.int32)


def run(root):
    out = HERE / 'readout_budget'; out.mkdir(exist_ok=True)
    assert not (out/'START.json').exists(), 'Preserve original attempt'
    for sub in ['parts', 'assignments']:
        (out/sub).mkdir(exist_ok=True)
    pool = json.loads((HERE/'readout_pool/SUMMARY.json').read_text())
    assert pool['status'] == 'complete' and pool['all_sizes_feasible']
    assert all(digest(HERE/'readout_pool'/p) == h for p, h in pool['output_hashes'].items())
    models = model_entries(root)
    paths = [Path(__file__), HERE/'READOUT_BUDGET_SPEC.md', HERE/'readout_pool/SUMMARY.json',
             HERE/'channels/SUMMARY.json', HERE/'channels/scores.csv',
             Path(sources.__code__.co_filename), Path(basis.__code__.co_filename),
             Path(model_entries.__code__.co_filename), root/'data/raw/hca_observations.csv.gz']
    paths += [root/a['checkpoint'] for a in models]
    for f in range(3):
        paths += [root/f'data/processed/fold_{f}'/n for n in ['expression_log1p.npz', 'partitions.npz', 'manifest.json', 'genes.csv']]
        paths += [HERE/f'readout_pool/fold_{f}.npz']
        paths += [HERE/f'channels/assignments/f{f}_s{s}.npz' for s in range(5)]
    hashes = {str(p.relative_to(root)): digest(p) for p in paths}
    save(out/'START.json', dict(utc=now(), input_hashes=hashes, models=models, cohorts=COHORTS))
    obs = pd.read_csv(root/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    labels, donors = obs.AuthorCellType.to_numpy(), obs.donor_id.to_numpy()
    old_scores = pd.read_csv(HERE/'channels/scores.csv')
    collected = []; numeric = []; completed = 0; started = time.monotonic(); max_diff = 0.
    for f in range(3):
        folder = root/f'data/processed/fold_{f}'
        x = sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        part = np.load(folder/'partitions.npz'); pools = np.load(HERE/f'readout_pool/fold_{f}.npz')
        meta = json.loads((folder/'manifest.json').read_text())
        markers = np.asarray(meta['panel_local']['cDC2']); genes = pd.read_csv(folder/'genes.csv', index_col=0)
        tt = part['test'][labels[part['test']] == 'cDC2']; yt = x[tt][:, markers].toarray()
        target_names = [str(genes.gene_symbols.iloc[k]) for k in markers]
        old = {s: np.load(HERE/f'channels/assignments/f{f}_s{s}.npz') for s in range(5)}
        draw_cache = {}
        for cohort in COHORTS:
            rr = pools[cohort]
            assert len(set(rr)) == len(rr)
            assert not np.isin(rr, np.r_[pools['excluded_fit_rows'], part['validation'], part['test']]).any()
            assert set(donors[rr]) <= set(meta['train_donors'])
            yy = x[rr][:, markers].toarray()
            for s in range(5):
                record = {f'j{j}': assignments(yy[:,j], donors[rr], f, s, j, cohort, old[s]) for j in range(len(markers))}
                draw_cache[cohort, s] = record
                np.savez_compressed(out/'assignments'/f'f{f}_s{s}_{cohort}.npz', train_rows=rr, test_rows=tt, **record)
        for a in [m for m in models if m['fold'] == f]:
            W = np.load(root/a['checkpoint'])['W'].astype(float); Q = basis(W); zt = np.asarray(x[tt]@Q.T)
            ident = {k:a[k] for k in ['fold','seed','encoder','condition','epoch']}
            name = f"f{f}_s{a['seed']}_{a['encoder']}_{a['condition']}_e{a['epoch']}"
            records = []; coeffs = {}
            for cohort in COHORTS:
                rr = pools[cohort]; yr = x[rr][:, markers].toarray(); zr = np.asarray(x[rr]@Q.T)
                weights = donor_weights(donors[rr])
                for j, k in enumerate(markers):
                    q = Q[:,k]; mu_c = weights@(zr-yr[:,j,None]*q)
                    for rep in [-1] + list(range(10)):
                        distribution = 'factual' if rep == -1 else 'randomized'
                        ir = np.arange(len(rr)) if rep == -1 else draw_cache[cohort,a['seed']][f'j{j}'][rep]
                        it = np.arange(len(tt)) if rep == -1 else old[a['seed']][f'j{j}_role1'][rep]
                        r, t = yr[ir,j], yt[it,j]; mu_r = float(weights@r)
                        train, _ = sources(zr, yr[:,j], q, mu_c, mu_r, r)
                        test, _ = sources(zt, yt[:,j], q, mu_c, mu_r, t)
                        for corner in ['both','context','direct']:
                            beta, intercept, diag = fit_within(train[corner], r, donors[rr])
                            pred = (test[corner]@beta+intercept).ravel()
                            key = f'{cohort}_j{j}_r{rep}_{corner}'
                            coeffs[key+'_beta'] = beta; coeffs[key+'_intercept'] = intercept
                            numeric.append(ident|dict(cohort=cohort, gene=target_names[j], distribution=distribution,
                                rep=rep, corner=corner, rank=diag['rank'],
                                smallest_singular=float(diag['singular_values'][-1]),
                                slope_norm=float(np.linalg.norm(beta)), direct_slope=float(q@beta[:,0])))
                            for donor in meta['test_donors']:
                                use = donors[tt] == donor
                                records.append(ident|dict(cohort=cohort, budget=len(rr), gene=target_names[j],
                                    donor=donor, distribution=distribution, rep=rep, corner=corner)|
                                    metric(t[use], pred[use], yt[use,j]))
            raw = pd.DataFrame(records)
            raw.to_csv(out/'parts'/f'{name}.csv.gz', index=False, compression='gzip')
            np.savez_compressed(out/'parts'/f'{name}_coefficients.npz', Q=Q, **coeffs)
            keys = ['fold','seed','encoder','condition','epoch','cohort','budget','gene','donor','distribution','corner']
            avg = raw.groupby(keys, as_index=False)[METRICS].mean()
            checks = old_scores[(old_scores.fold==f)&(old_scores.seed==a['seed'])&
                (old_scores.encoder==a['encoder'])&(old_scores.condition==a['condition'])&
                (old_scores.epoch==a['epoch'])&(old_scores.decoder=='refit')&(old_scores.task=='marker')&
                old_scores.corner.isin(['both','context','direct'])]
            join = avg[avg.cohort=='n100'].merge(checks, on=['fold','seed','encoder','condition','epoch','gene','donor','distribution','corner'],
                validate='one_to_one', suffixes=('_new','_old'))
            assert len(join) == len(checks) == len(avg[avg.cohort=='n100'])
            for m in METRICS:
                np.testing.assert_allclose(join[m+'_new'], join[m+'_old'], atol=2e-9, rtol=2e-9, equal_nan=True)
                max_diff = max(max_diff, float(np.nanmax(np.abs(join[m+'_new']-join[m+'_old']))))
            collected.append(avg); completed += 1
            save(out/'PROGRESS.json', dict(utc=now(), completed=completed, total=len(models), seconds=time.monotonic()-started,
                                         original100_max_difference=max_diff))
            if completed == 1:
                projected = (time.monotonic()-started)*len(models)
                save(out/'TIMING_GATE.json', dict(projected_seconds=projected, cap_seconds=2700, passed=projected<=2700))
                if projected > 2700: raise RuntimeError('Preserve first encoder; throughput gate exceeded')
            print(json.dumps(ident|dict(completed=completed, seconds=time.monotonic()-started)), flush=True)
    pd.concat(collected,ignore_index=True).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(numeric).to_csv(out/'numerics.csv.gz',index=False,compression='gzip')
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),encoders=completed,
        original100_max_difference=max_diff,input_hashes=hashes,
        output_hashes={n:digest(out/n) for n in ['scores.csv','numerics.csv.gz']}))


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
