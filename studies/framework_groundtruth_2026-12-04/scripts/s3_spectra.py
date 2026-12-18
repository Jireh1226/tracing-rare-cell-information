"""Stage 3 pre-pass, CPU. Eigenvalues of the unweighted covariance of each marrow training sample and the spread of its
target cells. From these: the largest safe loss share at each dimension and the index and band of every condition,
which are the predictions hashed before any marrow fit.

Training cells only; nothing held out is read and no model is fitted. Same arithmetic as s2_spectra.py.
Usage: s3_spectra.py FOLD        (all three draws)
"""
import json
import sys
import time

import numpy as np
import torch

import fw
import s3_common as s3


def eigenvalues(xs):
    a = torch.as_tensor(xs.toarray(), dtype=torch.float64)
    a.sub_(a.mean(0)).div_(len(a) ** .5)
    g = a.T @ a if a.shape[0] >= a.shape[1] else a @ a.T
    del a
    return torch.linalg.eigvalsh(g).flip(0)[:fw.N_EIGENVALUES].clamp_min(0).numpy()


def main(k):
    dest = s3.S3 / 'spectra'
    dest.mkdir(exist_ok=True)
    x, meta = s3.load()
    fz = json.loads((fw.HERE / 'stage2/FROZEN_VALUES.json').read_text())
    tr = set(s3.fold_rows(meta, k)['training'].tolist())
    for r in range(3):
        t0 = time.monotonic()
        sets = s3.load_unit(k, r)
        idx, is_t = s3.sample_rows(sets)
        assert set(idx.tolist()) <= tr and set(sets['unseen_t'].tolist()) <= tr and set(sets['unseen_o'].tolist()) <= tr
        n1, n = int(is_t.sum()), len(idx)
        ev = eigenvalues(x[idx])
        tau2 = fw.target_spread(x[sets['target']])
        natural = n1 / n
        raw = {d: fz['m_safe'] * n1 * float(ev[d]) / tau2 for d in s3.DIMS}            # largest safe loss share, SPEC.md section 4
        share_safe = {d: max(raw[d], natural) for d in s3.DIMS}
        index = {'N': {d: fw.index(natural, n1, tau2, ev, d) for d in s3.DIMS}, 'W': {d: fw.index(s3.SHARE_HIGH, n1, tau2, ev, d) for d in s3.DIMS}}
        for d in s3.DIMS:
            index[f'S{d}'] = {d: fw.index(share_safe[d], n1, tau2, ev, d)}
        out = {'unit': s3.unit_name(k, r), 'fold': k, 'draw': r, 'cells': n, 'target_cells': n1, 'genes': int(x.shape[1]), 'tau2': tau2, 'eigenvalues': ev.tolist(),
               'share_natural': natural, 'share_safe_unclipped': {str(d): raw[d] for d in s3.DIMS}, 'share_safe': {str(d): share_safe[d] for d in s3.DIMS},
               'index': {c: {str(d): v for d, v in q.items()} for c, q in index.items()},
               'band': {c: {str(d): s3.band(v) for d, v in q.items()} for c, q in index.items()},
               'cells_needed_for_5_percent': {str(d): s3.SHARE_HIGH * tau2 / (fz['m_safe'] * float(ev[d])) for d in s3.DIMS},
               'seconds': time.monotonic() - t0}
        fw.write_json(dest / f'{s3.unit_name(k, r)}.json', out)
        print('SPECTRA', s3.unit_name(k, r), 'tau2 %.0f | eigenvalue d+1 at d = 5, 10, 50, 200: %s | safe share %s | index at 5%% %s | %.0f s' % (
            tau2, ' '.join('%.2f' % ev[d] for d in s3.DIMS), ' '.join('%.4f' % share_safe[d] for d in s3.DIMS),
            ' '.join('%.2f' % index['W'][d] for d in s3.DIMS), out['seconds']), flush=True)
    print('SPECTRA_DONE', k, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(8)
    main(int(sys.argv[1]))
