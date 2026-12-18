"""Stage 2 pre-pass. Eigenvalues of the unweighted covariance of every training sample, and the spread of every target set.

Training cells only; nothing held out is read and no model is fitted. These numbers give the memorisation index of every
condition (SPEC.md section 3), which is the prediction recorded in FREEZE.txt before the grid is launched.
Usage: s2_spectra.py TARGET FOLD     (all three draws)
"""
import sys
import time

import numpy as np
import torch

import fw
from common import fold

dev = torch.device('cuda')
SAMPLES = sorted({(t, o) for t, o, _ in fw.CONDITIONS.values()})


def eigenvalues(xs):
    """Largest eigenvalues of the covariance of the rows of xs (uniform weights), through the smaller of the two Gram forms."""
    a = torch.as_tensor(xs.toarray(), dtype=torch.float64, device=dev)
    a.sub_(a.mean(0)).div_(len(a) ** .5)
    g = a.T @ a if a.shape[0] >= a.shape[1] else a @ a.T
    del a
    ev = torch.linalg.eigvalsh(g).flip(0)[:fw.N_EIGENVALUES].clamp_min(0).cpu().numpy()
    del g
    torch.cuda.empty_cache()
    return ev


def main(target, f):
    dest = fw.HERE / 'stage2/spectra'
    dest.mkdir(parents=True, exist_ok=True)
    ix, genes, xg, symbols = fold(f)
    for r in range(3):
        t0 = time.monotonic()
        sets, _ = fw.load_unit(target, f, r)
        out = {'target': target, 'fold': f, 'draw': r, 'genes': int(xg.shape[1]), 'samples': {}, 'tau2': {}}
        for tkey, okey in SAMPLES:
            idx = np.sort(np.r_[sets[tkey], sets[okey]])
            out['samples'][f'{tkey}+{okey}'] = {'cells': int(len(idx)), 'eigenvalues': eigenvalues(xg[idx]).tolist()}
        for tkey in ['t50', 't140', 't280', 't500', 'fake140']:
            out['tau2'][tkey] = fw.target_spread(xg[sets[tkey]])
        out['seconds'] = time.monotonic() - t0
        fw.write_json(dest / f'{fw.unit_name(target, f, r)}.json', out)
        print('SPECTRA', target, f, r, 'tau2 t140 %.0f | eigenvalue 51 of the 28,000-cell sample %.2f | %.0f s' % (
            out['tau2']['t140'], out['samples']['t140+o27860']['eigenvalues'][50], out['seconds']), flush=True)
    print('SPECTRA_DONE', target, f, flush=True)


if __name__ == '__main__':
    torch.set_num_threads(4)
    main(sys.argv[1], int(sys.argv[2]))
