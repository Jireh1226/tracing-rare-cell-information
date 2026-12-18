"""Stage 4 fits: exact weighted PCA and the tied ReLU autoencoder for one unit of the kidney-cancer sections. Saves models only.

Only spots of the fitted sections are loaded. Nothing held out is read and nothing is evaluated here; that is s4_eval.py.
The fitting function is the one of Stage 2 (s2_fit.fit), unchanged.
Usage: s4_fit.py FOLD DRAW
"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import fw
import s4_common as s4
from s2_fit import fit


def main(k, r):
    started = time.monotonic()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    unit = s4.unit_name(k, r)
    x, meta = s4.load()
    training = s4.fold_rows(meta, k)['training']
    sets = s4.load_unit(k, r)
    conds, sp = s4.conditions(k, r)
    files = [Path(__file__).resolve(), fw.HERE / 'scripts/s4_common.py', fw.HERE / 'scripts/s2_fit.py', fw.HERE / 'scripts/fw.py', fw.EXT / 'scripts/s2_rarity_grid.py',
             s4.PREP / 'log_cpm.npz', s4.PREP / 'metadata.npz', s4.S4 / f'samples/{unit}.npz', s4.S4 / f'spectra/{unit}.json',
             s4.S4 / 'ADDENDUM.md', fw.HERE / 'stage2/FROZEN_VALUES.json']
    hashes = {str(p): fw.sha(p) for p in files}
    dest = s4.S4 / f'fits/{unit}'
    dest.mkdir(parents=True, exist_ok=False)
    fw.write_json(dest / 'BEFORE_FITTING.json', {'utc': datetime.now(timezone.utc).isoformat(), 'fold': k, 'draw': r, 'source_hashes': hashes})
    log = []
    for name, (share, dims) in conds.items():
        idx, is_t = s4.sample_rows(sets, name)
        assert np.all(np.isin(idx, training)) and len(set(idx)) == len(idx) == s4.N_CELLS and np.array_equal(is_t, s4.target_labels()[idx])
        wts = fw.share_weights(is_t, share)
        out, seconds = fit(x[idx], wts, dims, r, max(s4.DIMS))
        np.savez_compressed(dest / f'models_{name}.npz', spot_id=meta['spot_id'][idx], weighted_group=is_t, **out)
        log.append({'condition': name, 'cells': int(len(idx)), 'group_cells': int(is_t.sum()), 'loss_share': float(wts[is_t].sum() / wts.sum()),
                    'dims': list(dims), 'pca_components_saved': int(max(s4.DIMS)), 'pca_residual': float(out['pca_residual']), 'epochs': int(out['epochs']), 'seconds': seconds})
        print('FIT', unit, name, 'marked %d | loss share %.4f | dims %s | %s' % (
            log[-1]['group_cells'], log[-1]['loss_share'], list(dims), ' '.join('%s %.0fs' % kv for kv in seconds.items())), flush=True)
    assert all(fw.sha(p) == h for p, h in hashes.items())
    fw.write_json(dest / 'FIT_DONE.json', {'status': 'complete', 'fits': log, 'seconds': time.monotonic() - started, 'unchanged_inputs': hashes,
                                           'torch': torch.__version__, 'numpy': np.__version__, 'gpu': torch.cuda.get_device_name(0)})
    print('FIT_DONE', unit, round(time.monotonic() - started), flush=True)


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]))
