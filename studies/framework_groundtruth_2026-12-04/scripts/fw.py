"""Shared definitions for the final phase. Every quantity here is defined in SPEC.md, section 3.

Reads the study's existing data and scripts; writes nothing outside framework_groundtruth_2026-12-04/.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '4')
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/work/rare-cell-study')
REVIEW = ROOT / 'claude_review_20261118'
EXT = ROOT / 'robustness_extension_2026-11-19'
HERE = ROOT / 'framework_groundtruth_2026-12-04'
for _p in (REVIEW / 'scripts', EXT / 'scripts'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# Provisional values of SPEC.md section 4. Stage 1 may change each once; the final values are in FREEZE.txt.
M_SAFE, M_UNSAFE, GAP_THRESHOLD = 0.4, 0.9, 1.25
DIMS = (5, 10, 25, 50, 100, 200)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, obj):
    path = Path(path)
    assert str(path.resolve()).startswith(str(HERE)), path
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + '\n')


def pooling_weight(n_target, n_other):
    """Weight of the target group in the pooled covariance of a training sample with these group sizes (by degrees of freedom)."""
    return (n_target - 1) / (n_target + n_other - 2)


def separation(zt, zo, a_t=None):
    """Mahalanobis distance between the mean codes of two groups with their pooled covariance.

    a_t is the weight of the target group's covariance in the pool. It is set from the training sample of the condition
    (pooling_weight) and used unchanged for fitted, unseen and validation cells, so that the measure does not depend on
    how many cells of each group a comparison set happens to hold. None pools by the sizes of the two groups given.
    'corrected' is the unbiased estimate for equal group covariances: squared separation times (v - d - 1) / v, with v
    the degrees of freedom of the pooled covariance, minus d * (1/n_target + 1/n_other), floor zero.
    """
    zt, zo = np.asarray(zt, np.float64), np.asarray(zo, np.float64)
    nt, no, d = len(zt), len(zo), zt.shape[1]
    ct, co = zt - zt.mean(0), zo - zo.mean(0)
    if a_t is None:
        a_t = pooling_weight(nt, no)
    pooled = a_t * (ct.T @ ct) / (nt - 1) + (1 - a_t) * (co.T @ co) / (no - 1)
    v = 1.0 / (a_t ** 2 / (nt - 1) + (1 - a_t) ** 2 / (no - 1))
    dz = zt.mean(0) - zo.mean(0)
    raw2 = float(dz @ np.linalg.solve(pooled, dz))
    cor2 = max(0.0, raw2 * (v - d - 1) / v - d * (1.0 / nt + 1.0 / no)) if v > d + 1 else float('nan')
    return {'raw': float(np.sqrt(raw2)), 'corrected': float(np.sqrt(cor2)), 'n_target': int(nt), 'n_other': int(no), 'degrees_of_freedom': float(v)}


def gap_ratio(fitted, unseen):
    """G: corrected separation of fitted cells over corrected separation of unseen cells. None if the denominator is zero."""
    return fitted['corrected'] / unseen['corrected'] if unseen['corrected'] > 0 else None


def target_spread(x_target):
    """tau^2: mean squared distance of the training target cells from their own mean, over all genes (sparse or dense rows)."""
    mu = np.asarray(x_target.mean(0)).ravel()
    sq = x_target.multiply(x_target).sum() if hasattr(x_target, 'multiply') else float((np.asarray(x_target) ** 2).sum())
    return float(sq / x_target.shape[0] - mu @ mu)


def index(loss_share, n_target, tau2, unweighted_eigenvalues, d):
    """Memorisation index m = (loss share / number of distinct target cells) * tau^2 / lambda_{d+1}.

    unweighted_eigenvalues: eigenvalues, largest first, of the unweighted covariance of the same training sample.
    """
    return float(loss_share / n_target * tau2 / unweighted_eigenvalues[d])


def band(m, safe=M_SAFE, unsafe=M_UNSAFE):
    return 'safe' if m <= safe else 'unsafe' if m >= unsafe else 'between'


def share_weights(is_target, share):
    """Loss weights that give the target cells the stated share of the total weight (None keeps a uniform loss). Mean weight 1."""
    w = np.ones(len(is_target))
    if share is not None:
        p = float(is_target.mean())
        w[is_target] = share * (1 - p) / (p * (1 - share))
        w /= w.mean()
        assert np.isclose(w[is_target].sum() / w.sum(), share)
    return w


def weighted_leverage(z_centered, weights, eigenvalues, d):
    """Code dimensions taken by each cell in an exact weighted PCA: leverages sum to d over the sample."""
    wn = weights / weights.sum()
    return wn * (z_centered[:, :d] ** 2 / eigenvalues[:d]).sum(1)


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2 design (SPEC.md section 6). name: (target set, background set, loss share or None for a uniform loss)
CONDITIONS = {
    'A': ('t140', 'o27860', None), 'W1': ('t140', 'o27860', .01), 'W2': ('t140', 'o27860', .02), 'AW': ('t140', 'o27860', .05),
    'W10': ('t140', 'o27860', .10), 'W20': ('t140', 'o27860', .20),
    'B': ('t140', 'o2660', None), 'C': ('t50', 'o9950', None), 'CW': ('t50', 'o9950', .05), 'E': ('t500', 'o9500', None),
    'N50W': ('t50', 'o27950', .05), 'N280W': ('t280', 'o27720', .05), 'N500W': ('t500', 'o27500', .05),
}
WEIGHT_SERIES = ['A', 'W1', 'W2', 'AW', 'W10', 'W20']       # 140 cells in 28,000 at 0.5, 1, 2, 5, 10, 20%
COUNT_SERIES = ['N50W', 'AW', 'N280W', 'N500W']             # 5% in 28,000 cells with 50, 140, 280, 500 target cells
DIM_SERIES = ['A', 'AW', 'N500W']                           # fitted at every dimension in DIMS
NOGATE = ['A', 'AW', 'N500W']                               # K2: refitted at d = 50 without the gating genes
GATING_GENES = ['TRDV2', 'TRAV1-2', 'KLRB1']
TARGETS = ['Vd2', 'MAIT']
PANELS = {'Vd2': ['TRGV9', 'TRDV2', 'TRDC'], 'MAIT': ['SLC4A10', 'TRAV1-2', 'LTK']}
PRESENTATIONS = 400 * 28000
N_EIGENVALUES = 256


def unit_name(target, f, r):
    return f'{target}_fold{f}_draw{r}'


def load_unit(target, f, r):
    """Index arrays (rows of the full cell table) for every sample set of one unit, and the protein labels."""
    from common import meta, _cache
    meta()
    lab = np.load(HERE / 'stage2/labels_protein.npz')
    s = np.load(HERE / f'stage2/samples/{unit_name(target, f, r)}.npz')
    sets = {k: np.array([_cache['ci'][c] for c in s[k]]) for k in s.files}
    return sets, {k: lab[k] for k in ['Vd2', 'MAIT', 'near_Vd2', 'near_MAIT']}


def sample_rows(sets, condition):
    tkey, okey, share = CONDITIONS[condition]
    idx = np.sort(np.r_[sets[tkey], sets[okey]])
    return idx, np.isin(idx, sets[tkey]), share


def epochs_for(n_cells):
    return round(PRESENTATIONS / n_cells)


def _ci():
    """Cell identifier -> row of the full cell table."""
    from common import meta, _cache
    meta()
    return _cache['ci']
