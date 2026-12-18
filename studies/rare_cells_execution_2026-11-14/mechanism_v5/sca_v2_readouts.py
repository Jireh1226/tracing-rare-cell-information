"""Original-budget SCA readouts after completion of repaired representations."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT),str(ROOT/'amendment_v2')]
from readouts import fit_readouts
from common import guard,digest,save,now


def run(root,timing_only):
    started=time.monotonic();assert os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    src=HERE/'sca_v2_fits/SUMMARY.json';sca=json.loads(src.read_text())
    assert sca['status']=='complete' and len(sca['records'])==60
    assert {(r['fold'],r['seed'],r['condition'],r['role']) for r in sca['records']}=={
        (f,s,c,role) for f in range(3) for s in range(5) for c in ['high','low'] for role in ['primary','sensitivity']}
    assert all(digest(root/p)==h for p,h in sca['input_hashes'].items())
    oldpath=root/'results/secondary_selection_v1/SUMMARY.json';old=json.loads(oldpath.read_text())
    prior=float(old['wall_seconds']);assert old['status']=='complete'
    out=HERE/'sca_v2_readouts';out.mkdir(exist_ok=True)
    paths=[Path(__file__),HERE/'SCA_V2_READOUT_SPEC.md',src,oldpath,root/'data/raw/hca_observations.csv.gz',
        Path(fit_readouts.__code__.co_filename)]
    for f in range(3):
        paths += [root/f'data/processed/fold_{f}'/n for n in ['expression_log1p.npz','partitions.npz','manifest.json']]
    paths += [root/r['loadings_path'] for r in sca['records']]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    trial=[r for r in sca['records'] if (r['fold'],r['seed'],r['condition'])==(0,0,'low')]
    assert len(trial)==2
    if timing_only:
        assert not (out/'START.json').exists();save(out/'START.json',dict(utc=now(),input_hashes=hashes))
        jobs=trial;records=[];charged=0.
    else:
        gate=json.loads((out/'TIMING_GATE.json').read_text());assert gate['passed']
        assert json.loads((out/'START.json').read_text())['input_hashes']==hashes
        assert not (out/'GRID_START.json').exists();save(out/'GRID_START.json',dict(utc=now()))
        records=gate['records'];jobs=[r for r in sca['records'] if r not in trial];charged=gate['elapsed_seconds']
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    target=(obs.AuthorCellType=='cDC2').to_numpy();related=obs.AuthorCellType.isin(['cDC2','Pre-cDC']).to_numpy()
    matrix=None;lastfold=None
    for r in jobs:
        reserve=1.5*max([r['seconds'] for r in records] or [60.])
        if prior+charged+time.monotonic()-started+reserve>=28800:raise RuntimeError('Preservepartial; secondarycap')
        tick=time.monotonic();f=r['fold']
        if f!=lastfold:
            folder=root/f'data/processed/fold_{f}';matrix=sparse.load_npz(folder/'expression_log1p.npz');part=np.load(folder/'partitions.npz');lastfold=f
        path=root/r['loadings_path'];assert digest(path)==r['loadings_sha256'];loading=np.load(path)['loadings']
        features=np.asarray(matrix@loading,dtype=np.float32)
        dest=out/f"f{f}_s{r['seed']}_{r['condition']}_{r['role']}";assert not dest.exists()
        fit_readouts(features,target,part['probe'],part['validation'],related,r['seed'],dest)
        selection=json.loads((dest/'selection.json').read_text());configs=selection['configurations']
        assert len(configs)==18 and sum(c['family']=='linear' for c in configs)==9
        assert not any(c.get('warnings') for c in configs),'Warnings require audit before heldoutscoring'
        item={k:r[k] for k in ['fold','seed','condition','role','width']}
        item.update(folder=str(dest.relative_to(root)),seconds=time.monotonic()-tick,
            scores_sha256=digest(dest/'scores.npz'),selection_sha256=digest(dest/'selection.json'),
            artifact_hashes={n:digest(dest/n) for n in ['scaler.npz','linear.npz','mlp.npz']})
        records.append(item);save(out/'PROGRESS.json',dict(utc=now(),completed=len(records),total=60))
        print(json.dumps(dict(completed=len(records),seconds=item['seconds'])),flush=True)
    assert all(digest(root/p)==h for p,h in hashes.items())
    elapsed=time.monotonic()-started
    if timing_only:
        estimate=prior+1.5*60*max(elapsed/2,max(r['seconds'] for r in records))
        save(out/'TIMING_GATE.json',dict(passed=estimate<=28800,estimated_seconds=estimate,cap=28800,
            elapsed_seconds=elapsed,records=records,test_outcomes_scored=False))
    else:
        assert len(records)==60
        save(out/'SUMMARY.json',dict(status='complete',utc=now(),records=records,input_hashes=hashes,
            elapsed_seconds=charged+elapsed,prior_secondary_seconds=prior,test_outcomes_scored=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--timing',action='store_true');a=p.parse_args()
    run(guard(a.root),a.timing)
