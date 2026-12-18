"""Versioned amendment utilities; original study files are read-only inputs."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def json_default(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, indent=2, default=json_default, allow_nan=False) + '\n')
    tmp.replace(path)


def now():
    return datetime.now(timezone.utc).isoformat()


def guard(root):
    root = Path(root).resolve()
    if root.stat().st_uid != os.getuid():
        raise PermissionError('Project root is not owned by this account')
    if not (root / 'data/processed/fold_0/manifest.json').is_file():
        raise ValueError('Expected prepared rare-cell project root')
    os.umask(0o077)
    return root


def geometry(W, markers):
    """D, row-space leverage and panel-restricted D have different estimands."""
    W = np.asarray(W, dtype=np.float64)
    markers = np.asarray(markers, dtype=int)
    gram_rows = W[:, markers].T @ W
    norm2 = np.square(W).sum(0)
    denominator = np.square(gram_rows).sum(1)
    numerator = np.square(norm2[markers])
    D = np.divide(numerator, denominator, out=np.zeros(len(markers)), where=denominator > 0)
    within = np.square(gram_rows[:, markers]).sum(1)
    restricted = np.divide(numerator, within, out=np.zeros(len(markers)), where=within > 0)
    # SVD gives the row-space projector without squaring the condition number.
    _, s, vh = np.linalg.svd(W, full_matrices=False)
    tol = max(W.shape) * np.finfo(float).eps * s[0] if len(s) else 0
    keep = s > tol
    leverage = np.square(vh[keep]).sum(0)
    all_den = np.einsum('ij,ij->j', W, (W @ W.T) @ W)
    all_D = np.divide(np.square(norm2), all_den, out=np.zeros_like(norm2), where=all_den > 0)
    assert np.all(all_D <= leverage + 1e-8)
    assert all_D.sum() <= keep.sum() + 1e-8
    return {'D': D, 'norm': np.sqrt(norm2[markers]), 'leverage': leverage[markers],
            'restricted_D': restricted,
            'outside_fraction': np.divide(denominator-within, denominator,
                out=np.zeros(len(markers)), where=denominator > 0),
            'all_D_sum': all_D.sum(), 'rank': int(keep.sum()),
            'weight_norm_squared': norm2.sum(), 'all_leverage_sum': leverage.sum()}


def zero_replacement(low, eligible, labels, donors, seed):
    """Replace target rows; retain pool size, background and update count."""
    from study_core import stratified_draw
    low, eligible = np.asarray(low), np.asarray(eligible)
    keep = low[labels[low] != 'cDC2']
    candidates = np.setdiff1d(eligible[labels[eligible] != 'cDC2'], keep)
    replacement = stratified_draw(candidates, donors, labels, len(low)-len(keep), seed)
    zero = np.sort(np.concatenate([keep, replacement]))
    assert len(zero) == len(np.unique(zero)) == len(low)
    assert not np.any(labels[zero] == 'cDC2')
    assert np.isin(keep, zero).all() and np.isin(zero, eligible).all()
    return zero, replacement
