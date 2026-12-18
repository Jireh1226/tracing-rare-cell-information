"""G controls: does the excess-over-linear-ceiling certificate detect superposition, and where do the
earlier decoder-based statistics fail? K = 200 features, m = 50, tied ReLU model and exact PCA.

Regimes
  uniform      independent sparse features (2% active, U[0,1])
  unequal      the same with amplitudes decaying 20-fold across features
  correlated   50 groups of 4 sharing activation, independent magnitudes (the anchor's construction)
  mixture      10 dense factors spread over all features, plus the sparse features on top
  pooling      30 dense factors spread over all features, small noise, nothing sparse
  dense        200 independent dense features
  neglect      uniform, but features 0-19 are active in 0.2% of training rows
"""
import sys

import numpy as np
import torch

from common import OUT, save
from diag import diagnostics
from g_common import train_tied, pca_code, decode, fit_readouts, excess, r2_test

K, M = 200, 50
REGIMES = ['uniform', 'unequal', 'correlated', 'mixture', 'pooling', 'dense', 'neglect']


def make(regime, rows, rng, train):
    sparse = lambda p=.02: rng.uniform(size=(rows, K)) * (rng.random((rows, K)) < p)
    if regime == 'uniform':
        return sparse()
    if regime == 'unequal':
        return sparse() * (0.985 ** np.arange(K))
    if regime == 'correlated':
        act = np.repeat(rng.random((rows, K // 4)) < .02, 4, axis=1)
        return rng.uniform(size=(rows, K)) * act
    if regime in ('mixture', 'pooling'):
        r = 10 if regime == 'mixture' else 30
        load = np.random.default_rng(77).gamma(1., 1., size=(K, r)) / r
        dense = np.abs(rng.normal(size=(rows, r))) @ load.T * (.3 if regime == 'mixture' else 1.)
        return dense + (sparse() if regime == 'mixture' else .02 * np.abs(rng.normal(size=(rows, K))))
    if regime == 'dense':
        return rng.uniform(size=(rows, K))
    if regime == 'neglect':
        x = sparse()
        if train:
            x[:, :20] = rng.uniform(size=(rows, 20)) * (rng.random((rows, 20)) < .002)
        return x


def main(regimes, seeds):
    rows = []
    for regime in regimes:
        for seed in seeds:
            rng = np.random.default_rng(500 + seed)
            xtr, xva, xte = make(regime, 20000, rng, True), make(regime, 5000, rng, False), make(regime, 10000, rng, False)
            models = {'relu': (*train_tied(xtr, M, True, seed=seed), True), 'pca': (*pca_code(xtr, M), False)}
            for name, (w, b, relu) in models.items():
                own = r2_test(decode(xte, w, b, relu), xte)
                own_val = r2_test(decode(xva, w, b, relu), xva)
                ro = fit_readouts(xtr @ w.T, xtr, xva @ w.T, xva, xte @ w.T, xte, seed=seed)
                rec = {'regime': regime, 'seed': seed, 'model': name,
                       'own_decoder': excess(own, xte, M, own_val), 'linear_readout': excess(ro['lin'], xte, M, ro['lin_val']),
                       'mlp_readout': excess(ro['nl'], xte, M, ro['nl_val']),
                       'recovered_half_own': int((own >= .5).sum()), 'recovered_half_mlp': int((ro['nl'] >= .5).sum()),
                       'recovered_half_linear': int((ro['lin'] >= .5).sum()),
                       'mean_r2_own': float(own.mean()), 'mean_r2_mlp': float(ro['nl'].mean()), 'mean_r2_linear': float(ro['lin'].mean())}
                for key in ('own_decoder', 'linear_readout', 'mlp_readout'):
                    rec[key].pop('prefix_curve', None)
                # the earlier decoder-based statistics, on 20 spread-out features
                stats = []
                for j in range(5, K, 10):
                    wj = w[:, j]
                    ctx = (xtr @ w.T) @ wj - (wj @ wj) * xtr[:, j]
                    d = diagnostics(w, b, relu, xte, j, np.zeros(len(xte), int), float(ctx.mean()), float(xtr[:, j].mean()),
                                    np.random.default_rng(seed), n_perm=3)
                    if d is not None:
                        stats.append(d)
                agg = lambda k: float(np.mean([s[k] for s in stats]))
                rec['decoder_stats'] = {k: agg(k) for k in ['norm2', 'own_variation_benefit', 'permuted_own_skill',
                                                            'context_variation_benefit', 'context_target_correlation']}
                rec['old_rule_superposition_side_fraction'] = float(np.mean([
                    s['own_variation_benefit'] > .55 and s['permuted_own_skill'] > .64 and s['norm2'] > .87 for s in stats]))
                rows.append(rec)
                print('G-synth', regime, seed, name, 'S own %.1f mlp %.1f lin %.1f | ceiling %.1f | excess own %+.1f mlp %+.1f (prefix %+.1f) | recovered>=.5: own %d mlp %d lin %d | old rule frac %.2f' % (
                    rec['own_decoder']['S'], rec['mlp_readout']['S'], rec['linear_readout']['S'], rec['mlp_readout']['ceiling'],
                    rec['own_decoder']['excess'], rec['mlp_readout']['excess'], rec['mlp_readout'].get('prefix_excess', float('nan')),
                    rec['recovered_half_own'], rec['recovered_half_mlp'], rec['recovered_half_linear'],
                    rec['old_rule_superposition_side_fraction']), flush=True)
                save(OUT / 'G_synth.json', rows)
    print('G_SYNTH_DONE', flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main(sys.argv[1:] or REGIMES, range(3))
