"""Numerically refined PCA, same donor splits and readout selection protocol."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(k,'4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import time
import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from run_hao_readouts import digest,save,sampling_weights,fit_logistic,fit_nn,predict_nn,test_scores

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'

def run_fold(fold):
    out=DATA/f'pca_refined_fold{fold}'
    out.mkdir(exist_ok=True)
    if (out/'LOCK.json').exists():
        raise RuntimeError('Existing refined PCA run')
    previous=DATA/f'readouts_fold{fold}'
    assert (previous/'RESULTS.json').exists()
    save(out/'LOCK.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'hashes':{p.name:digest(p) for p in [Path(__file__),ROOT/'PCA_NUMERICAL_AMENDMENT.md',
                                          ROOT/'HAO_EXPERIMENT_PROTOCOL.md',ROOT/'run_hao_readouts.py']}})
    meta=np.load(DATA/'metadata.npz')
    ci={c:i for i,c in enumerate(meta['cell_id'])}
    gi={g:i for i,g in enumerate(meta['gene_id'])}
    x=sparse.load_npz(DATA/'log_tcells.npz')
    results=[]
    for seed in range(3):
        split=np.load(previous/f'split_seed{seed}.npz')
        rep,probe,val,test=[np.array([ci[c] for c in split[k]]) for k in
                          ['representation_cells','classifier_cells','validation_cells','test_cells']]
        genes=np.array([gi[g] for g in split['genes']])
        a=x[rep][:,genes].toarray()
        start=time.monotonic()
        pc=PCA(50,svd_solver='arpack',tol=1e-7,random_state=seed).fit(a)
        a-=pc.mean_
        z=a @ pc.components_.T
        lambdas=np.sum(z.astype(np.float64)**2,axis=0)/(len(a)-1)
        cov_v=a.T @ z / (len(a)-1)
        residual=np.linalg.norm(cov_v-pc.components_.T*lambdas,axis=0)/lambdas
        orth=float(np.max(np.abs(pc.components_ @ pc.components_.T-np.eye(50))))
        check={'seconds':time.monotonic()-start,'max_relative_eigen_residual':float(residual.max()),
               'orthogonality_error':orth,'passed':bool(residual.max()<1e-4 and orth<1e-4)}
        save(out/f'numerics_seed{seed}.json',check)
        assert check['passed'],check
        np.savez_compressed(out/f'pca_seed{seed}.npz',components=pc.components_,mean=pc.mean_)
        print('REFINED_PCA',fold,seed,json.dumps(check),flush=True)
        del a,z,cov_v
        zp,zv,zt=[pc.transform(x[idx][:,genes].toarray()) for idx in [probe,val,test]]
        for width in [20,50]:
            raw=[z[:,:width] for z in [zp,zv,zt]]
            variable=raw[0].var(0)>0
            scaler=StandardScaler().fit(raw[0][:,variable])
            pp,vv,tt=[np.ascontiguousarray(scaler.transform(z[:,variable]),dtype=np.float32) for z in raw]
            np.savez_compressed(out/f'scale_seed{seed}_width{width}.npz',variable=variable,mean=scaler.mean_,scale=scaler.scale_)
            for target in ['MAIT','gdT']:
                y=(meta['celltype.l2'][probe]==target).astype(int)
                yv=(meta['celltype.l2'][val]==target).astype(int)
                w=sampling_weights(y,np.mean(meta['celltype.l2'][np.r_[rep,probe]]==target))
                for family in ['logistic','MLP']:
                    if family=='logistic':
                        m,details=fit_logistic(pp,y,w,vv,yv,meta['donor'][val])
                    else:
                        m,details=fit_nn(pp,y,w,vv,yv,meta['donor'][val],seed)
                    stem=f'{seed}_PCA{width}_{target}_{family}'
                    save(out/f'selection_{stem}.json',details)
                    if family=='logistic':
                        np.savez_compressed(out/f'model_{stem}.npz',coef=m.coef_,intercept=m.intercept_)
                        p=m.predict_proba(tt)[:,1]
                    else:
                        torch.save(m.state_dict(),out/f'model_{stem}.pt')
                        p=predict_nn(m,tt)
                    yt=(meta['celltype.l2'][test]==target).astype(int)
                    np.savez_compressed(out/f'predictions_{stem}.npz',cell_id=meta['cell_id'][test],
                                        donor=meta['donor'][test],y=yt,p=p)
                    row={'fold':fold,'seed':seed,'representation':f'PCA{width}',
                         'target':target,'family':family,'solver':'ARPACK',
                         'validation_loss':details['validation_loss'],
                         'test':test_scores(yt,p,meta['donor'][test])}
                    results.append(row);save(out/'PROGRESS.json',results)
                    print('REFINED_READOUT',fold,seed,width,target,family,flush=True)
                    del m
    save(out/'RESULTS.json',results)
    print('REFINED_FOLD_COMPLETE',fold,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folds',type=int,nargs='+',required=True)
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    with threadpool_limits(4):
        for fold in args.folds:run_fold(fold)
