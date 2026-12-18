"""Stage 4 (SPEC.md section 7, "Stage 4 (spatial)"; stage4/ADDENDUM.md): shared definitions for the kidney-cancer sections.

Meylan et al. 2022, 10x Visium on FFPE tumour sections (GSE175540). The target is the set of spots marked TLS (tertiary
lymphoid structure) in the annotation files deposited with the data. Everything is written under stage4/. The frozen files
of the earlier stages are imported and not changed.
"""
import json

import numpy as np
from scipy import sparse

import fw

S4 = fw.HERE / 'stage4'
DATA = S4 / 'data'
PREP = S4 / 'prepared'
# the 11 FFPE sections that have a TLS annotation file, with their GEO sample accessions
SECTIONS = {'ffpe_c_2': 'GSM5924030', 'ffpe_c_3': 'GSM5924031', 'ffpe_c_4': 'GSM5924032', 'ffpe_c_7': 'GSM5924033', 'ffpe_c_20': 'GSM5924035',
            'ffpe_c_21': 'GSM5924036', 'ffpe_c_34': 'GSM5924037', 'ffpe_c_36': 'GSM5924038', 'ffpe_c_39': 'GSM5924039', 'ffpe_c_45': 'GSM5924040',
            'ffpe_c_51': 'GSM5924041'}
DIMS = (5, 10, 50)                               # code dimensions of the PCA codes (one decomposition gives all three)
RELU_DIMS = (5, 50)                              # the ReLU model is fitted at the dimension predicted safe and the one predicted unsafe
N_TARGET, N_CELLS = 80, 16000                    # fitted marked spots and spots per training sample (0.5%)
SHARE_LOW, SHARE_HIGH = 0.005, 0.05
MIN_UNSEEN_TARGET = 50
RATIO_TOLERANCE = 0.15                           # addendum, rule R1
TOL = 1e-9
_cache = {}


def load():
    """Expression (log1p of counts per million, spots by genes, CSR float32) and the spot table."""
    if 'x' not in _cache:
        _cache['x'] = sparse.load_npz(PREP / 'log_cpm.npz').tocsr()
        with np.load(PREP / 'metadata.npz') as f:
            _cache['meta'] = {k: f[k] for k in f.files}
        _cache['ci'] = {c: i for i, c in enumerate(_cache['meta']['spot_id'])}
    return _cache['x'], _cache['meta']


def fold_rows(meta, k):
    """Fold k is tested, the next fold is the validation fold, and every other section is fitted (including the section
    without marked spots, which belongs to no fold). Spots without a label are in none of the three sets."""
    lab, f = meta['label'] >= 0, meta['fold']
    val = (k + 1) % 4
    ix = {'training': np.flatnonzero(lab & (f != k) & (f != val)), 'validation': np.flatnonzero(lab & (f == val)), 'test': np.flatnonzero(lab & (f == k))}
    for a, b in [('training', 'validation'), ('training', 'test'), ('validation', 'test')]:
        assert not set(meta['section'][ix[a]]) & set(meta['section'][ix[b]])
    return ix


def unit_name(k, r):
    return f'fold{k}_draw{r}'


def load_unit(k, r):
    load()
    s = np.load(S4 / f'samples/{unit_name(k, r)}.npz')
    return {key: np.array([_cache['ci'][c] for c in s[key]]) for key in s.files}


def target_labels():
    _, meta = load()
    return meta['label'] == 1


def band(m):
    """Frozen bands of Stage 2, with a tolerance so that a share set exactly at the safe edge counts as safe."""
    fz = json.loads((fw.HERE / 'stage2/FROZEN_VALUES.json').read_text())
    return 'safe' if m <= fz['m_safe'] + TOL else 'unsafe' if m >= fz['m_unsafe'] - TOL else 'between'


def conditions(k, r):
    """Conditions of one unit: name -> (loss share or None for a uniform loss, dimensions of the ReLU fits), and its spectra file.
    A: 80 marked spots in 16,000 (0.5%). AW: the same sample with the marked spots weighted to a 5% loss share.
    F: 16,000 spots with marked spots at the share they have in the fitted sections (natural frequency)."""
    sp = json.loads((S4 / f'spectra/{unit_name(k, r)}.json').read_text())
    return {'A': (None, RELU_DIMS), 'AW': (SHARE_HIGH, RELU_DIMS), 'F': (None, RELU_DIMS)}, sp


def sample_rows(sets, condition):
    tkey, okey = ('f_target', 'f_other') if condition == 'F' else ('target', 'other')
    idx = np.sort(np.r_[sets[tkey], sets[okey]])
    return idx, np.isin(idx, sets[tkey])
