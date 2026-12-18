"""Stage 3 (SPEC.md section 7, "Stage 3 claims"; stage3/ADDENDUM.md): shared definitions for the marrow data.

Luecken et al. 2021, bone marrow CITE-seq (GSE194122). Reads the downloaded file and the arrays prepared from it;
everything is written under stage3/. The frozen files of Stage 2 are imported and not changed.
"""
import json

import numpy as np
from scipy import sparse

import fw

S3 = fw.HERE / 'stage3'
H5AD = S3 / 'data/GSE194122_cite_BMMC_processed.h5ad'
PREP = S3 / 'prepared'
MARKERS = ['CD1C', 'FCER1A', 'CLEC10A']          # fixed in SPEC.md before the data were opened
DIMS = (5, 10, 50, 200)
SITES = ['site1', 'site2', 'site3', 'site4']
SHARED_DONOR = 'donor1'                          # measured at every site; never in validation or test
N_TARGET, N_CELLS = 100, 20000                   # fitted target cells and cells per training sample (0.5%)
SHARE_HIGH = 0.05
MIN_UNSEEN_TARGET = 50
TOL = 1e-9
_cache = {}


def load():
    """Expression (log1p of counts per million, cells by genes, CSR float32) and the cell table."""
    if 'x' not in _cache:
        _cache['x'] = sparse.load_npz(PREP / 'log_cpm.npz').tocsr()
        with np.load(PREP / 'metadata.npz') as f:
            _cache['meta'] = {k: f[k] for k in f.files}
        _cache['ci'] = {c: i for i, c in enumerate(_cache['meta']['cell_id'])}
    return _cache['x'], _cache['meta']


def fold_rows(meta, k):
    """Fold k: SITES[k] is the test site and the next site the validation site; the other two sites are fitted.
    Batches of the donor measured at every site are used for fitting only, so no donor and no site is shared."""
    test, val = SITES[k], SITES[(k + 1) % 4]
    own = meta['donor'] != SHARED_DONOR
    ix = {'training': np.flatnonzero(~np.isin(meta['site'], [test, val])),
          'validation': np.flatnonzero((meta['site'] == val) & own),
          'test': np.flatnonzero((meta['site'] == test) & own)}
    for a, b in [('training', 'validation'), ('training', 'test'), ('validation', 'test')]:
        assert not set(meta['site'][ix[a]]) & set(meta['site'][ix[b]]) and not set(meta['donor'][ix[a]]) & set(meta['donor'][ix[b]])
    return ix


def unit_name(k, r):
    return f'{SITES[k]}_draw{r}'


def load_unit(k, r):
    load()
    s = np.load(S3 / f'samples/{unit_name(k, r)}.npz')
    return {key: np.array([_cache['ci'][c] for c in s[key]]) for key in s.files}


def target_labels():
    _, meta = load()
    lab = np.load(S3 / 'labels_cd1c.npz')
    assert np.array_equal(lab['cell_id'], meta['cell_id'])
    return lab['cDC2']


def marker_index(symbols):
    out = []
    for s in MARKERS:
        hit = np.flatnonzero(symbols == s)
        assert len(hit) == 1, s
        out.append(int(hit[0]))
    return np.array(out)


def band(m):
    """Frozen bands of Stage 2, with a tolerance so that a share set exactly at the safe edge counts as safe."""
    fz = json.loads((fw.HERE / 'stage2/FROZEN_VALUES.json').read_text())
    return 'safe' if m <= fz['m_safe'] + TOL else 'unsafe' if m >= fz['m_unsafe'] - TOL else 'between'


def conditions(k, r):
    """Conditions of one unit from its frozen spectra file: name -> (loss share or None, dimensions fitted)."""
    sp = json.loads((S3 / f'spectra/{unit_name(k, r)}.json').read_text())
    out = {'N': (None, DIMS), 'W': (SHARE_HIGH, DIMS)}
    for d in DIMS:
        out[f'S{d}'] = (sp['share_safe'][str(d)], (d,))
    return out, sp


def sample_rows(sets):
    idx = np.sort(np.r_[sets['target'], sets['other']])
    return idx, np.isin(idx, sets['target'])
