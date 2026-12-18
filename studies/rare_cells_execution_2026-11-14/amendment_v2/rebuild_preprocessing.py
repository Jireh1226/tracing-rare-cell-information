"""Rebuild preprocessing from immutable raw cache in a new project-owned subtree.

This checks reproducibility of data selection, not just hashes of saved outputs.
The original generator is imported unchanged; only its output root and JSON
writer are redirected. The latter handles NumPy scalars without manual repairs.
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from common import digest, guard, now, save
HERE=Path(__file__).resolve().parent


def main(root):
    out=root/'amendment_v2/raw_rebuild'
    if out.exists():raise RuntimeError('Preserve existing rebuild; choose a new version for another attempt')
    for p in ['data/raw','data/processed','manifests']:(out/p).mkdir(parents=True,exist_ok=True)
    raw=json.loads((root/'manifests/raw_cache.json').read_text())
    for key,name in [('counts_sha256','hca_counts.npz'),('obs_sha256','hca_observations.csv.gz'),('genes_sha256','gene_metadata.csv.gz')]:
        src=root/'data/raw'/name
        assert digest(src)==raw[key]
        # A symlink shares read-only source input without a second large copy.
        # The unchanged preparation script only reads these three files.
        (out/'data/raw'/name).symlink_to(src)
    shutil.copy2(root/'manifests/raw_cache.json',out/'manifests/raw_cache.json')
    sys.path.insert(0,str(root/'scripts'))
    cache=importlib.import_module('build_raw_cache')
    cache.ROOT=out;cache.save_json=save
    preparation=importlib.import_module('prepare_data')
    preparation.ROOT=out;preparation.save_json=save
    start=time.monotonic();oldcwd=Path.cwd()
    try:
        os.chdir(out)
        with threadpool_limits(limits=2):preparation.main()
    finally:os.chdir(oldcwd)
    checks=[]
    for f in range(3):
        old=root/f'data/processed/fold_{f}';new=out/f'data/processed/fold_{f}'
        pd.testing.assert_frame_equal(pd.read_csv(old/'genes.csv'),pd.read_csv(new/'genes.csv'))
        a,b=sparse.load_npz(old/'expression_log1p.npz'),sparse.load_npz(new/'expression_log1p.npz')
        np.testing.assert_array_equal(a.indptr,b.indptr);np.testing.assert_array_equal(a.indices,b.indices)
        np.testing.assert_array_equal(a.data,b.data)
        for name in ['partitions.npz']+[f'samples_seed_{s}.npz' for s in range(5)]:
            a,b=np.load(old/name),np.load(new/name)
            assert a.files==b.files
            for k in a.files:np.testing.assert_array_equal(a[k],b[k])
        np.testing.assert_array_equal(np.load(old/'training_reference_mean.npy'),np.load(new/'training_reference_mean.npy'))
        om,nm=json.loads((old/'manifest.json').read_text()),json.loads((new/'manifest.json').read_text())
        assert om['panel_local']==nm['panel_local'] and om['panels']==nm['panels']
        checks.append({'fold':f,'expression_exact':True,'genes_panels_exact':True,'splits_and_draws_exact':True})
    save(root/'amendment_v2/raw_rebuild_audit.json',{'status':'passed','utc':now(),'seconds':time.monotonic()-start,
        'checks':checks,'raw_cache_sha256':digest(root/'manifests/raw_cache.json'),
        'preparation_source_sha256':digest(root/'scripts/prepare_data.py'),'adapter_sha256':digest(__file__),
        'scope':'Actual raw-cache-to-prepared-data rebuild; no new preprocessing choices or test-based selection'})
    print('Raw-cache rebuild matches original numerical arrays, panels and sample IDs exactly')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(guard(a.root))
