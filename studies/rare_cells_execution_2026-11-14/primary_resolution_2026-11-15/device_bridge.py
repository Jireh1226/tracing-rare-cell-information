"""One original fit on GPU1: timing and numerical-device comparison, no new seeds."""
import json
import os
import sys
from pathlib import Path

ROOT = Path('/work/rare-cell-study')
sys.path.insert(0, str(ROOT/'scripts'))
import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits
from build_raw_cache import save_json, sha256
from study_core import dimensionality
from train_ae import fit_ae


def main():
    assert Path.cwd().resolve()==ROOT
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    limiter = threadpool_limits(limits=1)
    out = ROOT/'primary_resolution_2026-11-15'
    data = ROOT/'data/processed/fold_0'
    x = sparse.load_npz(data/'expression_log1p.npz')
    p = np.load(data/'partitions.npz')
    samples = np.load(data/'samples_seed_0.npz')
    original = ROOT/'results/main_fits_v1/f0_s0_d8_high_relu'
    # Engineering bridge criterion, declared before this reproduction:
    # same selected epoch; validation MSE relative difference <=1e-5;
    # |panel A difference| <=1e-5. Failure means CPU for fresh representation fits.
    lock = dict(original_config=sha256(original/'config.json'), fitter=sha256(ROOT/'scripts/train_ae.py'),
                core=sha256(ROOT/'scripts/study_core.py'), script=sha256(__file__),
                criterion='same epoch, rel validation MSE <=1e-5, abs A <=1e-5; otherwise use CPU')
    save_json(out/'BRIDGE_LOCK.json', lock)
    result = fit_ae(x[samples['high']].toarray(), x[p['validation']].toarray(),
        8,0,True,out/'device_bridge',device='cuda',
        metadata={'scope':'original f0s0high technical GPU bridge, not new evidence','lock':lock})
    old = json.loads((original/'result.json').read_text())
    wo = np.load(original/'selected.npz')['W']
    wn = np.load(out/'device_bridge/selected.npz')['W']
    markers = json.loads((data/'manifest.json').read_text())['panel_local']['cDC2']
    da = float(dimensionality(wn)[0][markers].mean()-dimensionality(wo)[0][markers].mean())
    relative = float(abs(result['best_validation_mse']/old['best_validation_mse']-1))
    report = dict(seconds=result['seconds'], original_seconds=old['seconds'],
        new_epoch=result['best_epoch'], original_epoch=old['best_epoch'],
        relative_validation_difference=relative, A_difference=da,
        passed=bool(result['best_epoch']==old['best_epoch'] and relative<=1e-5 and abs(da)<=1e-5),
        caveat='One-fit technical check cannot prove device equivalence across seeds; fresh results remain separate')
    save_json(out/'BRIDGE_RESULT.json', report)
    print(json.dumps(report), flush=True)


if __name__=='__main__':
    main()
