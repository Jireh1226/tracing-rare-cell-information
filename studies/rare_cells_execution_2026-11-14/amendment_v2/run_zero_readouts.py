"""Same readout implementation and label budget as the original study."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from common import digest, guard, now, save
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
sys.path.insert(0,str(HERE.parent))
from readouts import fit_readouts,ap_with_null


def gpu_gate():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
        raise RuntimeError('Only the user-approved GPU 1 is allowed for this stage')
    line=subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=memory.used,utilization.gpu',
                                  '--format=csv,noheader,nounits'],text=True).strip()
    memory,utilization=[int(v.strip()) for v in line.split(',')]
    if memory>500 or utilization>10:
        raise RuntimeError(f'GPU 1 is occupied; no sharing or stopping jobs: {line}')
    return {'memory_mib_before':memory,'utilization_before':utilization}


def main(root):
    out=root/'amendment_v2/zero_readouts';out.mkdir(parents=True,exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Readouts already complete')
    gate=gpu_gate()
    torch.set_num_threads(2)
    fits=json.loads((root/'amendment_v2/zero/SUMMARY.json').read_text())['fits']
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    target=(obs.AuthorCellType=='cDC2').to_numpy()
    related=obs.AuthorCellType.isin(['cDC2','Pre-cDC']).to_numpy()
    donors=obs.donor_id.to_numpy()
    records=[];audit=[];start=time.monotonic()
    for fold in range(3):
        folder=root/f'data/processed/fold_{fold}'
        x=sparse.load_npz(folder/'expression_log1p.npz')
        parts=np.load(folder/'partitions.npz');meta=json.loads((folder/'manifest.json').read_text())
        for fit in [f for f in fits if f['fold']==fold]:
            model=np.load(root/fit['run']/'selected.npz')
            features=x@model['W'].T
            dest=out/Path(fit['run']).name
            scores=fit_readouts(features,target,parts['probe'],parts['validation'],related,fit['seed'],dest)
            selection=json.loads((dest/'selection.json').read_text())
            flags=[c for c in selection['configurations'] if c['family']=='linear' and c['warnings']]
            audit.append({'run':fit['run'],'selection_sha256':digest(dest/'selection.json'),
                          'scores_sha256':digest(dest/'scores.npz'),'convergence_flags':flags})
            for donor in meta['test_donors']:
                rows=parts['test'][(donors[parts['test']]==donor)&related[parts['test']]]
                for family in ['linear','mlp']:
                    records.append({k:fit[k] for k in ['fold','seed','width','model','condition']}|
                        {'donor':donor,'family':family,
                         **ap_with_null(target[rows],scores[family][rows],100000+int(donor.split('BM')[-1]))})
            save(out/'progress.json',{'completed':len(audit),'planned':45,'seconds':time.monotonic()-start})
    pd.DataFrame(records).to_csv(out/'donor_scores.csv',index=False)
    save(out/'SUMMARY.json',{'status':'complete','utc':now(),'records':audit,'gpu_gate':gate,
        'seconds':time.monotonic()-start,'source_readouts_sha256':digest(root/'scripts/readouts.py'),
        'script_sha256':digest(__file__)})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):main(guard(a.root))
