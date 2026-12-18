"""Full-label sensitivity on existing seed-0 representations; test donors stay held out."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(k,'4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
from datetime import datetime,timezone
import argparse
import json
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from gpu_logistic import fit
from run_hao_readouts import digest,save,macro_loss,test_scores

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'

def run_fold(fold):
    out=DATA/f'full_labels_fold{fold}'
    out.mkdir(exist_ok=True)
    if (out/'LOCK.json').exists():raise RuntimeError('Existing sensitivity')
    save(out/'LOCK.json',{'utc':datetime.now(timezone.utc).isoformat(),
         'hashes':{p.name:digest(p) for p in [Path(__file__),ROOT/'gpu_logistic.py',ROOT/'LABEL_SUPPLY_CHECK.md']}})
    meta=np.load(DATA/'metadata.npz'); x=sparse.load_npz(DATA/'log_tcells.npz')
    ci={c:i for i,c in enumerate(meta['cell_id'])}; gi={g:i for i,g in enumerate(meta['gene_id'])}
    split=np.load(DATA/f'readouts_fold{fold}/split_seed0.npz')
    train=np.sort(np.array([ci[c] for c in np.r_[split['representation_cells'],split['classifier_cells']]]))
    val=np.array([ci[c] for c in split['validation_cells']]); test=np.array([ci[c] for c in split['test_cells']])
    genes=np.array([gi[g] for g in split['genes']])
    assert not set(meta['donor'][train]) & set(meta['donor'][test])
    np.savez_compressed(out/'split.npz',training_cells=meta['cell_id'][train],
                        validation_cells=meta['cell_id'][val],test_cells=meta['cell_id'][test],genes=split['genes'])
    raw=[x[r][:,genes].toarray() for r in [train,val,test]]
    results=[]
    for rep in ['expression','PCA20','PCA50','AE20','AE50']:
        if rep=='expression':
            z=raw
        elif rep.startswith('PCA'):
            pc=np.load(DATA/f'pca_refined_fold{fold}/pca_seed0.npz')
            width=int(rep[3:]); w=pc['components'][:width]
            z=[v @ w.T-pc['mean'] @ w.T for v in raw]
        else:
            width=int(rep[2:])
            state=torch.load(DATA/f'ae_fold{fold}/ae_seed0_width{width}.pt',map_location='cpu',weights_only=True)
            w=state['W'].numpy()
            z=[v @ w.T for v in raw]
        variable=z[0].var(0)>0
        scaler=StandardScaler().fit(z[0][:,variable])
        a,b,c=[np.ascontiguousarray(scaler.transform(v[:,variable]),dtype=np.float64) for v in z]
        np.savez_compressed(out/f'scale_{rep}.npz',variable=variable,mean=scaler.mean_,scale=scaler.scale_)
        tensor=torch.as_tensor(a,device='cuda')
        for target in ['MAIT','gdT']:
            y=(meta['celltype.l2'][train]==target).astype(int)
            yv=(meta['celltype.l2'][val]==target).astype(int)
            records=[]; candidates=[]; grid=[.001,.01,.1,1.,10.,100.]
            def candidate(cc):
                w,bias,info=fit(tensor,y,cc)
                if info['converged']:
                    pv=expit(b@w+bias)
                    info['validation_loss']=macro_loss(yv,pv,meta['donor'][val])
                    candidates.append((info['validation_loss'],cc,w,bias))
                records.append(info)
                print('FULL_LABEL_FIT',fold,rep,target,cc,info['seconds'],info['converged'],flush=True)
            for cc in grid:candidate(cc)
            for _ in range(2):
                assert candidates,'No converged candidate'
                best=min(candidates,key=lambda v:(v[0],v[1]))
                if best[1]==min(grid):cc=min(grid)/10
                elif best[1]==max(grid):cc=max(grid)*10
                else:break
                grid.append(cc);candidate(cc)
            best=min(candidates,key=lambda v:(v[0],v[1]))
            details={'selected_C':best[1],'validation_loss':best[0],
                     'boundary_after_extension':best[1] in [min(grid),max(grid)],'trials':records}
            stem=f'{rep}_{target}'
            save(out/f'selection_{stem}.json',details)
            np.savez_compressed(out/f'model_{stem}.npz',coef=best[2],intercept=best[3])
            p=expit(c@best[2]+best[3]);yt=(meta['celltype.l2'][test]==target).astype(int)
            np.savez_compressed(out/f'predictions_{stem}.npz',cell_id=meta['cell_id'][test],
                                donor=meta['donor'][test],y=yt,p=p)
            row={'fold':fold,'seed':0,'representation':rep,'target':target,'family':'logistic',
                 'training_labels':len(train),'validation_loss':best[0],
                 'test':test_scores(yt,p,meta['donor'][test])}
            results.append(row);save(out/'PROGRESS.json',results)
        del tensor,a,b,c,z
    save(out/'RESULTS.json',results)
    print('FULL_LABEL_FOLD_COMPLETE',fold,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folds',type=int,nargs='+',required=True)
    args=p.parse_args();torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(4):
        for fold in args.folds:run_fold(fold)
