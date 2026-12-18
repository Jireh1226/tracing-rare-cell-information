"""Reproduce the original selected-checkpoint estimand, never epoch-400 proxies."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, t


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def interval(values, level=.95):
    x = np.asarray(values, dtype=float)
    sd = x.std(ddof=1)
    half = t.ppf((1+level)/2, len(x)-1)*sd/np.sqrt(len(x))
    return dict(n=len(x), mean=float(x.mean()), sd=float(sd), lower=float(x.mean()-half),
                upper=float(x.mean()+half), half_width=float(half))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root, out = args.root, args.out
    source = root/'results/analysis_v1/RESULTS.json'
    original = json.loads(source.read_text())
    fits = [r for r in original['records'] if r['width_role']=='primary' and r['model']=='relu']
    assert len(fits)==45
    lookup = {(r['fold'], r['seed'], r['condition']):r for r in fits}
    seeds = sorted({r['seed'] for r in fits})
    assert seeds==list(range(5))
    out.mkdir(parents=True, exist_ok=False)
    components, summaries, folds, endpoints = [], [], [], {}
    for name, a, b in [('H1','low','high'), ('H2','weighted','low')]:
        X = []
        for seed in seeds:
            row = []
            for fold in range(3):
                ra, rb = lookup[fold,seed,a], lookup[fold,seed,b]
                da, db = np.array(ra['geometry']['marker_D']), np.array(rb['geometry']['marker_D'])
                assert len(da)==len(db)==20
                d = da-db
                np.testing.assert_allclose(d.mean(), ra['geometry']['A']-rb['geometry']['A'], atol=1e-15, rtol=0)
                for j, value in enumerate(d):
                    components.append(dict(endpoint=name, seed=seed, fold=fold, marker_index=j,
                                           difference=float(value), contribution=float(value/60)))
                folds.append(dict(endpoint=name, seed=seed, fold=fold, difference=float(d.mean())))
                row.extend(d)
            X.append(row)
            summaries.append(dict(endpoint=name, seed=seed, difference=float(np.mean(row))))
        X = np.asarray(X)
        result = interval(X.mean(axis=1))
        covariance = np.cov(X, rowvar=False, ddof=1)
        variance_from_components = float(covariance.sum()/60**2)
        np.testing.assert_allclose(variance_from_components, result['sd']**2, atol=1e-20, rtol=1e-10)
        marker_means = X.mean(axis=0)
        result.update(fold_means=X.reshape(5,3,20).mean(axis=(0,2)).tolist(),
                      positive_component_sum=float(marker_means.clip(min=0).sum()/60),
                      negative_component_sum=float(marker_means.clip(max=0).sum()/60),
                      mean_absolute_component=float(np.abs(marker_means).mean()),
                      positive_fold_marker_means=int((marker_means>0).sum()),
                      negative_fold_marker_means=int((marker_means<0).sum()),
                      variance_from_covariance=variance_from_components)
        # These exclusions are CI statements over a grid, not equivalence tests.
        result['effect_exclusions'] = [dict(delta=delta,
            predicted_effect_at_least_delta_excluded=bool(result['lower']>-delta if name=='H1' else result['upper']<delta))
            for delta in [.0001,.0002,.00025,.0005,.001,.002]]
        endpoints[name] = result
        np.save(out/f'{name}_seed_by_fold_marker.npy', X)
    maximum_sd = max(v['sd'] for v in endpoints.values())
    guard = maximum_sd*np.sqrt(4/chi2.ppf(.025,4))
    planning = [dict(n=n, fits=9*n,
        nominal_halfwidth=float(t.ppf(.975,n-1)*maximum_sd/np.sqrt(n)),
        simultaneous_variance_guard_halfwidth=float(t.ppf(.975,n-1)*guard/np.sqrt(n)))
        for n in [20,30,40,50,60,100,151,180]]
    result = dict(original_sha256=digest(source), script_sha256=digest(__file__),
        endpoints=endpoints, planning=planning,
        variance_guard='maximum of two one-sided97.5% sigma bounds, df4; normal-theory planning only',
        guarded_sd=float(guard),
        scope='Original five paired seeds, fixed marker occurrences, equal folds; descriptive decomposition, no gene-independence assumption')
    (out/'AUDIT.json').write_text(json.dumps(result, indent=2)+'\n')
    pd.DataFrame(components).to_csv(out/'marker_contributions.csv', index=False)
    pd.DataFrame(summaries).to_csv(out/'seed_contrasts.csv', index=False)
    pd.DataFrame(folds).to_csv(out/'fold_contrasts.csv', index=False)
    print(json.dumps(result, indent=2))


if __name__=='__main__':
    main()
