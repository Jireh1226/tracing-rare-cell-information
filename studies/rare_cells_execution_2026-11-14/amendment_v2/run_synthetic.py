"""Known-geometry controls and matched synthetic mechanism grid."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from common import digest, geometry, guard, now, save

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'))
sys.path.insert(0,str(HERE.parent))
from study_core import synthetic_data, restored_weights
from train_ae import fit_ae


def known_geometries():
    triangle=np.array([[1.,-.5,-.5],[0,np.sqrt(3)/2,-np.sqrt(3)/2]])
    cases=[('dedicated',np.eye(3),np.eye(3),True),
           ('nonlinear_shared_retention',triangle,np.eye(3),True),
           ('same_code_linear_decoder',triangle,np.eye(3),False),
           ('correlated_pooling',np.array([[1.,1.]])/np.sqrt(2),
             np.array([[0.,0.],[.5,.5],[1.,1.]]),False),
           ('neglected_target',np.array([[0.,1.]]),np.eye(2),True)]
    results=[]
    for name,W,x,relu in cases:
        pred=x@W.T@W
        if relu: pred=np.maximum(pred,0)
        own=x*np.square(W).sum(0)
        g=geometry(W,np.arange(W.shape[1]))
        results.append({'case':name,'W':W,'inputs':x,'relu':relu,'geometry':g,
            'mse_by_feature':np.square(pred-x).mean(0),
            'target_cross_term_removal_cost':float(np.square(own[:,0]-x[:,0]).mean()-np.square(pred[:,0]-x[:,0]).mean())})
    assert np.max(results[1]['mse_by_feature']) < 1e-20
    assert np.min(results[2]['mse_by_feature']) > .1
    assert np.max(results[3]['mse_by_feature']) < 1e-20
    assert results[4]['geometry']['D'][0] == 0
    return results


def generated(seed,regime):
    base=synthetic_data(seed)
    if regime=='independent': return base
    rng=np.random.default_rng(seed+610000)
    for split in ['low','high','validation','test']:
        x=base[split].copy()
        if regime=='correlated':
            x[:,1]=x[:,0];x[:,2]=x[:,0]
        else:
            for j in [1,2]:
                # Permuting the full column preserves every marginal value,
                # while breaking its case-level relationship to the target.
                x[:,j]=rng.permutation(x[:,0])
        base[split]=x
    return base


def measure(x,W,b,relu):
    W,b,x=W.astype(float),b.astype(float),x.astype(float)
    p=x@W.T@W+b
    if relu:p=np.maximum(p,0)
    mse=np.square(p-x).mean(0)
    constant=np.square(x-.025).mean(0)
    g=geometry(W,np.arange(x.shape[1]))
    active=x[:,0]>0
    own=np.square(W[:,0]).sum()*x[:,0]+b[0]
    if relu:own=np.maximum(own,0)
    return {'D':g['D'],'norm':g['norm'],'leverage':g['leverage'],
        'retention':1-mse/constant,'mse':mse,'constant_mse':constant,
        'target_active_mse':np.square(p[active,0]-x[active,0]).mean(),
        'target_inactive_mse':np.square(p[~active,0]).mean(),
        'target_cross_removed_cost':np.square(own-x[:,0]).mean()-mse[0],
        'weight_norm_squared':g['weight_norm_squared']}


def run(root):
    out=root/'amendment_v2/synthetic'
    out.mkdir(parents=True,exist_ok=True)
    sources={p.name:digest(p) for p in [HERE/'SPEC.md',HERE/'SYNTHETIC_ADDENDUM.md',HERE/'common.py',Path(__file__),root/'scripts/train_ae.py',root/'scripts/study_core.py']}
    lockpath=out/'lock.json'
    if lockpath.exists():
        assert json.loads(lockpath.read_text())['sources']==sources
    else:save(lockpath,{'utc':now(),'sources':sources,'planned_fits':180,'device':'cpu','threads':1})
    save(out/'known_geometries.json',known_geometries())
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    records=[];start=time.monotonic()
    with threadpool_limits(limits=1):
        for seed in range(5):
            for regime in ['independent','matched_marginals','correlated']:
                data=generated(seed,regime)
                for width in [8,32]:
                    for relu in [False,True]:
                        for condition in ['high','low','weighted']:
                            name=f's{seed}_{regime}_d{width}_{condition}_{"relu" if relu else "linear"}'
                            folder=out/'fits'/name
                            x=data['low' if condition=='weighted' else condition]
                            weights=restored_weights(x[:,0]>0) if condition=='weighted' else None
                            if (folder/'result.json').exists():
                                result=json.loads((folder/'result.json').read_text())
                            else:
                                result=fit_ae(x,data['validation'],width,seed,relu,folder,weights=weights,
                                    epochs=400,lr=.001,batch=512,device='cpu',
                                    metadata={'regime':regime,'condition':condition,'lock_sha256':digest(lockpath)})
                            for checkpoint in ['selected','200','400']:
                                path=folder/('selected.npz' if checkpoint=='selected' else f'checkpoint_{int(checkpoint):04d}.npz')
                                a=np.load(path)
                                records.append({'seed':seed,'regime':regime,'width':width,'relu':relu,
                                    'condition':condition,'checkpoint':checkpoint,'best_epoch':result['best_epoch'],
                                    **measure(data['test'],a['W'],a['b'],relu)})
                            save(out/'progress.json',{'completed':len(records)//3,'planned':180,'seconds':time.monotonic()-start})
    save(out/'SUMMARY.json',{'status':'complete','records':records,'fits':180,'seconds':time.monotonic()-start,
        'lock_sha256':digest(lockpath)})


def launch(root):
    out=root/'amendment_v2/synthetic';out.mkdir(parents=True,exist_ok=True)
    receipt=out/'job.json'
    if receipt.exists():raise RuntimeError('Already launched')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    cmd=[str(root/'.venv/bin/python'),str(HERE/'run_synthetic.py'),'--root',str(root),'run']
    with (out/'run.log').open('x') as log:
        p=subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(receipt,{'pid':p.pid,'utc':now(),'command':cmd})
    print(json.dumps({'pid':p.pid,'planned_fits':180}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('stage',choices=['run','launch','check']);a=p.parse_args();root=guard(a.root)
    if a.stage=='check':
        controls=known_geometries()
        for seed in range(5):
            i,c=generated(seed,'matched_marginals'),generated(seed,'correlated')
            for name in ['low','high','validation','test']:
                for j in [0,1,2]:np.testing.assert_array_equal(np.sort(i[name][:,j]),np.sort(c[name][:,j]))
        print('Known geometries and matched marginal controls passed')
    else:{'run':run,'launch':launch}[a.stage](root)
