"""Exact linear training-loss references for the new zero-target pools."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits

from common import digest,guard,now,save
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'));sys.path.insert(0,str(HERE.parent))
from study_core import weighted_pca


def main(root):
    out=root/'amendment_v2/zero_pca';out.mkdir(parents=True,exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('PCA references already computed')
    records=[];start=time.monotonic()
    for fold in range(3):
        x=sparse.load_npz(root/f'data/processed/fold_{fold}/expression_log1p.npz')
        for seed in range(5):
            sample=root/f'amendment_v2/zero/f{fold}_s{seed}_samples.npz'
            rows=np.load(sample)['zero'];a=x[rows].toarray().astype(float)
            W,b,values,loss=weighted_pca(a,9)
            mean=a.mean(0);W8=W[:8];b8=mean-(mean@W8.T)@W8
            loss8=loss+values[-1]/a.shape[1]
            p=out/f'f{fold}_s{seed}.npz';np.savez_compressed(p,W=W8,b=b8,eigenvalues=values)
            records.append({'fold':fold,'seed':seed,'train_mse':loss8,'mean_train_mse':np.square(a-mean).mean(),
                'cutoff_eigengap':values[-2]-values[-1],'sample_sha256':digest(sample),'pca_sha256':digest(p)})
            print(json.dumps({'zero_pca':{'fold':fold,'seed':seed}}),flush=True)
    save(out/'SUMMARY.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-start,'records':records,
        'script_sha256':digest(__file__),'scope':'Training-loss optimum reference; does not establish geometry convergence'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):main(guard(a.root))
