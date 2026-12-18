"""Training-only investigation of SCA v1's failed numerical null check.

No alternative SCA fit, no classifier, no validation/test cell outcomes. The
uncorrected variance is a diagnostic, not an approved replacement method.
"""
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.special import log_ndtr
from scipy.stats import hypergeom

from build_raw_cache import ROOT, save_json, sha256
from sca_reference import rank_statistics, neighborhood_logp, effective_tests


def summarize(logp, exponent):
    minimum_logp = logp.min(1)
    p = np.exp(np.maximum(minimum_logp, np.log(np.finfo(float).tiny)))
    adjusted = -np.expm1(exponent*np.log1p(-p))
    ordered = np.sort(adjusted)
    ecdf = np.arange(1, len(ordered)+1)/len(ordered)
    return {'exponent': int(exponent),
        'adjusted_minimum_rates': {str(a): float(np.mean(adjusted <= a)) for a in [.01,.05,.1,.5]},
        'uniform_CDF_distance': float(max(np.max(ecdf-ordered),
                                         np.max(ordered-(ecdf-1/len(ordered))))) }


def binary_example(n=20000, nonzero=20, k=6, observed=1):
    # Exact variance for ranks in binary data, with average ranks for ties.
    ties = (n-nonzero)**3-(n-nonzero)+nonzero**3-nonzero
    vf = ((n+1)-ties/(n*(n-1)))/12
    low_rank = (n-nonzero+1)/2
    high_rank = (n-nonzero+1+n)/2
    ranksum = (k-observed)*low_rank+observed*high_rank
    centered_sum = ranksum-k*(n+1)/2
    z = centered_sum/np.sqrt(k*(n-k)*vf)
    return {'n': n, 'nonzero': nonzero, 'neighborhood_size': k,
        'observed_nonzero': observed, 'normal_z': float(z),
        'normal_one_sided_p': float(np.exp(log_ndtr(-z))),
        'exact_one_sided_p': float(hypergeom.sf(observed-1, n, nonzero, k)),
        'interpretation': 'same random-subset null and observed statistic; normal tail versus exact hypergeometric tail'}


def main():
    assert Path.cwd().resolve() == ROOT
    destination = ROOT/'results/sca_null_diagnosis_v1.json'
    assert not destination.exists()
    folder = ROOT/'data/processed/fold_0'
    samples = np.load(folder/'samples_seed_0.npz')
    x = sparse.load_npz(folder/'expression_log1p.npz')[samples['low']].toarray()
    ranks, tied_variance = rank_statistics(x)
    untied_variance = np.full(x.shape[1], (len(x)+1)/12)
    rng = np.random.default_rng(872143)
    hoods = np.stack([rng.choice(len(x), 6, replace=False) for _ in range(5000)])
    records = {}
    for name, variance in [('v1_tie_corrected_normal', tied_variance),
                           ('uncorrected_normal_diagnostic_only', untied_variance)]:
        exponent = effective_tests(ranks, variance, seed=710000, k=6, trials=1000)
        logp, _ = neighborhood_logp(ranks, variance, hoods)
        item = summarize(logp, exponent)
        winning_gene = np.argmin(logp, axis=1)
        detection = np.mean(x>0, axis=0)[winning_gene]
        item['minimum_p_gene_detection_quantiles'] = dict(zip(
            ['0','.1','.5','.9','1'], np.quantile(detection, [0,.1,.5,.9,1]).tolist()))
        records[name] = item
    result = {'scope': 'post-hoc training-only numerical diagnosis; no SCA refit or classifier',
        'source_sha256': sha256(Path(__file__)),
        'sca_v1_source_sha256': sha256(ROOT/'scripts/sca_reference.py'),
        'real_training_neighborhoods': records,
        'binary_reference_examples': [binary_example(nonzero=m) for m in [20,100,1000]],
        'boundary': 'An uncorrected-variance result is not a repair recommendation; SciPy ranksums warns that its continuous-distribution approximation does not handle ties. These diagnostics cannot establish author-software parity.'}
    save_json(destination, result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
