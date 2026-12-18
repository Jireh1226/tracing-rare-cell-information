"""Shared read-only loaders for the review reanalysis. Writes only under OUT."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
import torch

STUDY = Path('/work/rare-cell-study')
DATA = STUDY / 'reproduction_20261118/output/hao'
RAR = DATA / 'rarity_mechanism'
MS = DATA / 'matched_steps'
OUT = STUDY / 'claude_review_20261118/out'
GDT = ['TRGV9', 'TRDV2', 'TRDC']
MAIT = ['SLC4A10', 'TRAV1-2', 'LTK']
PANELS = {'gdT': GDT, 'MAIT': MAIT}
CONDS = ['high', 'low', 'weighted']
WIDTH = 50

_cache = {}


def meta():
    if 'meta' not in _cache:
        with np.load(DATA / 'metadata.npz') as f:
            _cache['meta'] = {k: f[k] for k in f.files}
        m = _cache['meta']
        _cache['ci'] = {c: i for i, c in enumerate(m['cell_id'])}
        _cache['gi'] = {g: i for i, g in enumerate(m['gene_id'])}
    return _cache['meta']


def xall():
    if 'x' not in _cache:
        _cache['x'] = sparse.load_npz(DATA / 'log_tcells.npz').tocsr()
    return _cache['x']


def fold(f):
    """Cell index arrays, gene indices and the gene-sliced CSR matrix for one fold."""
    m = meta()
    ci, gi = _cache['ci'], _cache['gi']
    sp = np.load(RAR / f'fold{f}/split.npz')
    ix = {k.replace('_cells', ''): np.array([ci[c] for c in sp[k]])
          for k in ['training_cells', 'validation_cells', 'test_cells']}
    genes = np.array([gi[g] for g in sp['genes']])
    xg = xall()[:, genes].tocsr()
    symbols = m['gene_symbol'][genes]
    return ix, genes, xg, symbols


def marker_index(symbols, names):
    out = []
    for s in names:
        hit = np.flatnonzero(symbols == s)
        assert len(hit) == 1, s
        out.append(int(hit[0]))
    return np.array(out)


def sample(f, seed, cond):
    meta()
    s = np.load(RAR / f'fold{f}/sample_{seed}_{cond}.npz')
    idx = np.array([_cache['ci'][c] for c in s['cell_id']])
    return idx, s['weights'].astype(np.float64)


def state(path):
    s = torch.load(path, map_location='cpu', weights_only=True)
    return s['W'].numpy().astype(np.float64), s['b'].numpy().astype(np.float64)


def unit(f, arch, seed, cond):
    return RAR / f'fold{f}/{arch}_{seed}_{cond}'


def geometry(w):
    """D, leverage and norm for every column of w (m x G)."""
    w = np.asarray(w, np.float64)
    norm2 = np.sum(w * w, axis=0)
    denom = np.sum(w * ((w @ w.T) @ w), axis=0)
    d = np.divide(norm2 ** 2, denom, out=np.zeros_like(norm2), where=denom > 0)
    _, s, v = np.linalg.svd(w, full_matrices=False)
    rank = int((s > max(w.shape) * np.finfo(float).eps * s[0]).sum())
    lev = np.sum(v[:rank] ** 2, axis=0)
    return d, lev, np.sqrt(norm2), s, rank


def init_weights(seed, genes, width=WIDTH):
    """Recreate the paired initialization used by the study (CPU generator)."""
    torch.manual_seed(seed)
    w = torch.randn(width, genes) / genes ** .5
    b = torch.zeros(genes)
    h = hashlib.sha256()
    for t in (w, b):  # sorted keys: 'W' then 'b'
        h.update(t.numpy().tobytes())
    return w.numpy().astype(np.float64), h.hexdigest()


def save(path, obj):
    path = Path(path)
    assert str(path).startswith(str(OUT)), path
    path.parent.mkdir(parents=True, exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    path.write_text(json.dumps(obj, indent=1, default=conv) + '\n')
