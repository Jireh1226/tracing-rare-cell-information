"""Shared loading and statistics. Every average weights the eight donors equally after averaging seeds, as in the report."""
from pathlib import Path
from math import sqrt
import json
import numpy as np
from scipy import stats
HERE = Path(__file__).resolve().parents[1]; PROJECT = HERE.parent; ARMS = ['high', 'low', 'weighted']; SEEDS = range(10000, 10005); FOLD_DONORS = [(0, 1, 2), (3, 4), (5, 6, 7)]
def load(path): return json.loads(Path(path).read_text())
def observed(epoch=100, model='hidden'): return {(r['seed'], r['donor'], r['arm']): r for r in load(PROJECT / 'neuron_sharing_2026-12-15/tests/observed.json')['rows'] if r['model'] == model and r['epoch'] == epoch}
def leaders(): return {(r['seed'], r['donor'], r['arm']): (r['pick_target'], r['pick_precursor']) for r in load(PROJECT / 'neuron_sharing_2026-12-15/tests/extra.json')['rows']}
def table(f): return np.array([[[f(s, d, a) for a in ARMS] for d in range(8)] for s in SEEDS], float)       # seed x donor x condition
def pairs(T): return np.array([[T[:, list(ds)].mean(1)[i] for i in range(T.shape[0])] for ds in FOLD_DONORS])  # fold x seed x condition
def interval(v): v = np.asarray(v, float).ravel(); h = stats.t.ppf(.975, v.size - 1) * v.std(ddof=1) / sqrt(v.size); return v.mean(), v.mean() - h, v.mean() + h
def line(name, T, digits=3):
    """Donor-weighted means, then the two paired changes over 15 fold-seed pairs (t interval) with the count of pairs that rose."""
    P = pairs(T); out = f'{name:58s}' + ' '.join(f'{v:8.{digits}f}' for v in T.mean((0, 1)))
    for lab, i, j in [('rarity', 1, 0), ('weighting', 2, 1)]:
        c = P[..., i] - P[..., j]; m, lo, hi = interval(c); sd = interval(c.mean(0)); out += f' | {lab} {m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}] up in {int((c > 0).sum()):2d}/15, 5-seed interval [{sd[1]:+.{digits}f}, {sd[2]:+.{digits}f}]'
    print(out)
def share(x): x = np.maximum(np.asarray(x, float), 0); return x / x.sum()
def schoener(p, q): return float(np.minimum(p, q).sum())
