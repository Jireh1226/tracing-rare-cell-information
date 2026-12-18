"""Stage 3 fits: exact weighted PCA and the tied ReLU autoencoder for one marrow unit. Saves models only.

Only training cells are loaded. Nothing held out is read and nothing is evaluated here; that is s3_eval.py.
The fitting function is the one of Stage 2 (s2_fit.fit), unchanged.
Usage: s3_fit.py FOLD DRAW
"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import fw
import s3_common as s3
from s2_fit import fit


def main(k, r):
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    unit = s3.unit_name(k, r)
    x, meta = s3.load()
    ix = s3.fold_rows(meta, k)
    sets = s3.load_unit(k, r)
    conds, sp = s3.conditions(k, r)
    idx, is_t = s3.sample_rows(sets)
    assert np.all(np.isin(idx, ix['training'])) and len(set(idx)) == len(idx) == s3.N_CELLS and int(is_t.sum()) == s3.N_TARGET
    assert np.array_equal(is_t, s3.target_labels()[idx])
    files = [Path(__file__).resolve(), fw.HERE / 'scripts/s3_common.py', fw.HERE / 'scripts/s2_fit.py', fw.HERE / 'scripts/fw.py', fw.EXT / 'scripts/s2_rarity_grid.py',
             s3.PREP / 'log_cpm.npz', s3.PREP / 'metadata.npz', s3.S3 / 'labels_cd1c.npz', s3.S3 / f'samples/{unit}.npz', s3.S3 / f'spectra/{unit}.json',
             s3.S3 / 'ADDENDUM.md', fw.HERE / 'stage2/FROZEN_VALUES.json']
    hashes = {str(p): fw.sha(p) for p in files}
    dest = s3.S3 / f'fits/{unit}'
    dest.mkdir(parents=True, exist_ok=False)
    fw.write_json(dest / 'BEFORE_FITTING.json', {'utc': datetime.now(timezone.utc).isoformat(), 'fold': k, 'draw': r, 'source_hashes': hashes})
    xi, log = x[idx], []
    for name, (share, dims) in conds.items():
        wts = fw.share_weights(is_t, share)
        out, seconds = fit(xi, wts, dims, r, max(dims))
        np.savez_compressed(dest / f'models_{name}.npz', cell_id=meta['cell_id'][idx], weighted_group=is_t, **out)
        log.append({'condition': name, 'cells': int(len(idx)), 'group_cells': int(is_t.sum()), 'loss_share': float(wts[is_t].sum() / wts.sum()),
                    'dims': list(dims), 'pca_components_saved': int(max(dims)), 'pca_residual': float(out['pca_residual']), 'epochs': int(out['epochs']), 'seconds': seconds})
        print('FIT', unit, name, 'loss share %.4f | dims %s | %s' % (log[-1]['loss_share'], list(dims), ' '.join('%s %.0fs' % kv for kv in seconds.items())), flush=True)
    assert all(fw.sha(p) == h for p, h in hashes.items())
    fw.write_json(dest / 'FIT_DONE.json', {'status': 'complete', 'fits': log, 'seconds': time.monotonic() - started, 'unchanged_inputs': hashes,
                                           'torch': torch.__version__, 'numpy': np.__version__, 'gpu': torch.cuda.get_device_name(0)})
    print('FIT_DONE', unit, round(time.monotonic() - started), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
