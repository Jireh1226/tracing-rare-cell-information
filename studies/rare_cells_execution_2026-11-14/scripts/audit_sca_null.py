"""Exploratory numerical check prompted by SCA's large correction exponent.

Uses random neighborhoods of training expression only. No cell-type outcomes
or readouts, and no parameter adjustment in response to this diagnostic.
"""
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from build_raw_cache import ROOT, save_json, sha256
from sca_reference import rank_statistics, neighborhood_logp


def main():
    assert Path.cwd().resolve() == ROOT
    destination = ROOT/'results/sca_null_audit_v1.json'
    if destination.exists():
        raise RuntimeError('Null audit already exists; preserve it')
    model_path = ROOT/'results/sca_fits_v1/f0_s0_d8_low_sca/fit.json'
    model = json.loads(model_path.read_text())
    data = ROOT/'data/processed/fold_0'
    samples = np.load(data/'samples_seed_0.npz')
    x = sparse.load_npz(data/'expression_log1p.npz')[samples['low']].toarray()
    ranks, variance = rank_statistics(x)
    seed, trials, k = 872143, 5000, 6
    rng = np.random.default_rng(seed)
    neighborhoods = np.stack([rng.choice(len(x), k, replace=False) for _ in range(trials)])
    logp, _ = neighborhood_logp(ranks, variance, neighborhoods)
    minimum_logp = logp.min(1)
    minimum = np.exp(np.maximum(minimum_logp, np.log(np.finfo(float).tiny)))
    exponent = model['effective_tests']
    corrected = -np.expm1(exponent*np.log1p(-minimum))
    assert np.isfinite(corrected).all() and ((corrected >= 0) & (corrected <= 1)).all()
    order = np.sort(corrected)
    ecdf = np.arange(1, trials+1)/trials
    distance = float(max(np.max(ecdf-order), np.max(order-(ecdf-1/trials))))
    quantiles = [.01, .05, .1, .25, .5, .75, .9, .95, .99]
    report = {'scope': 'exploratory numerical null check; training expression only; no retuning',
        'model_sha256': sha256(model_path), 'implementation_sha256': sha256(ROOT/'scripts/sca_reference.py'),
        'script_sha256': sha256(Path(__file__)), 'seed': seed, 'trials': trials,
        'neighborhood_size': k, 'effective_tests': exponent,
        'corrected_minimum_p_rates': {str(cut): float(np.mean(corrected <= cut))
                                     for cut in [.01, .05, .1, .5]},
        'quantiles': quantiles, 'raw_minimum_logp_quantiles': np.quantile(minimum_logp, quantiles).tolist(),
        'corrected_minimum_p_quantiles': np.quantile(corrected, quantiles).tolist(),
        'distance_from_idealized_uniform_CDF': distance,
        'interpretation_boundary': 'The uniform CDF is an idealized reference; this is not a p-value or a test of biological accuracy. Discreteness, ties and asymptotic approximation can affect the reference.'}
    save_json(destination, report)
    print(json.dumps({'correction_exponent': exponent,
        'corrected_minimum_p_rates': report['corrected_minimum_p_rates'],
        'distance_from_idealized_uniform_CDF': distance}), flush=True)


if __name__ == '__main__':
    main()
