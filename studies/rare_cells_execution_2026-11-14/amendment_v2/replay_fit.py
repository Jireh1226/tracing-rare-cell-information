"""Actually reproduce a full original fit and test the metadata repair path."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from common import digest, guard, now, save
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'));sys.path.insert(0,str(HERE.parent))
from train_ae import fit_ae
from study_core import weighted_pca


def main(root):
    out=root/'amendment_v2/training_replay'
    original=root/'results/main_fits_v1/f0_s0_d8_low_relu'
    folder=root/'data/processed/fold_0'
    x=sparse.load_npz(folder/'expression_log1p.npz')
    parts=np.load(folder/'partitions.npz');rows=np.load(folder/'samples_seed_0.npz')['low']
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    start=time.monotonic()
    result=fit_ae(x[rows].toarray(),x[parts['validation']].toarray(),8,0,True,out,
        epochs=400,lr=.001,batch=512,device='cpu',metadata={'role':'reproduction audit; no selection from outcomes'})
    paths=['selected.npz']+[f'checkpoint_{e:04d}.npz' for e in [0,25,50,100,200,400]]
    for name in paths:
        a,b=np.load(original/name),np.load(out/name)
        for k in a.files:np.testing.assert_array_equal(a[k],b[k])
    old=json.loads((original/'result.json').read_text())
    assert result['best_epoch']==old['best_epoch']
    # Reproduce the NumPy-bool serialization case in the old CPU/PCA driver,
    # through the amendment writer, without changing its locked source file.
    toy=np.random.default_rng(11).normal(size=(50,8))
    W,b,e,loss=weighted_pca(toy,2)
    flag=np.float64(loss)>.05
    save(out/'numpy_pca_metadata.json',{'optimization_warning':flag,'train_mse':loss})
    assert isinstance(json.loads((out/'numpy_pca_metadata.json').read_text())['optimization_warning'],bool)
    save(root/'amendment_v2/training_replay_audit.json',{'status':'passed','utc':now(),
        'original':str(original.relative_to(root)),'array_identical_files':paths,
        'numpy_boolean_serialization':'passed','seconds':time.monotonic()-start,
        'script_sha256':digest(__file__),'scope':'One full 400-epoch representative fit; not a second full grid'})
    print('Original full fit reproduced exactly at all saved checkpoints; JSON repair passed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=1):main(guard(a.root))
