"""Declared initialization and nonlinear-readout controls, seed 0 only."""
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
from run_hao_readouts import digest,save,fit_nn,predict_nn,macro_loss,test_scores
from run_hao_ae import mse
from benchmark_hao_ae import TiedAE
from gpu_logistic import fit as gpu_fit

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'

def warm_fit(a,v,vd,w,mu,rate):
    torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    model=TiedAE(a.shape[1],len(w)).cuda()
    with torch.no_grad():
        model.W.copy_(torch.as_tensor(w,device='cuda'))
        m=torch.as_tensor(mu,device='cuda');model.b.copy_(m-(m@model.W.T)@model.W)
    opt=torch.optim.Adam(model.parameters(),lr=rate)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=5,threshold=1e-4,min_lr=1e-5)
    best=mse(model,v,vd);best_epoch=0;cap=200
    state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
    curve=[{'epoch':0,'validation_mse':best,'training_mse':mse(model,a)}]
    for epoch in range(1,401):
        perm=torch.randperm(len(a),device='cuda');total=0.
        for idx in perm.split(1024):
            opt.zero_grad(set_to_none=True);loss=((model(a[idx])-a[idx])**2).mean()
            assert torch.isfinite(loss);loss.backward();opt.step();total+=loss.item()*len(idx)
        scheduler.step(total/len(a))
        if epoch%5==0:
            vl=mse(model,v,vd)
            curve.append({'epoch':epoch,'validation_mse':vl,'training_mse':total/len(a),
                          'learning_rate':opt.param_groups[0]['lr']})
            if vl<best-1e-8:
                best,best_epoch=vl,epoch
                state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
            if epoch>=40 and epoch-best_epoch>=30:break
        if epoch==200:
            if best_epoch>=180:
                cap=400
                for g in opt.param_groups:g['lr']=max(1e-5,g['lr']/2)
            else:break
    model.load_state_dict(state)
    return state,{'initial_rate':rate,'selected_epoch':best_epoch,'epochs':epoch,
                  'validation_mse':best,'late_checkpoint_at_cap':epoch==cap and best_epoch>=cap-20,'curve':curve}

def linear(a,y,b,yv,vd):
    tensor=torch.as_tensor(a,dtype=torch.float64,device='cuda')
    trials=[];fits=[];grid=[.001,.01,.1,1.,10.,100.]
    def candidate(c):
        w,intercept,info=gpu_fit(tensor,y,c)
        if info['converged']:
            info['validation_loss']=macro_loss(yv,expit(b@w+intercept),vd)
            fits.append((info['validation_loss'],c,w,intercept))
        trials.append(info)
    for c in grid:candidate(c)
    for _ in range(2):
        assert fits
        best=min(fits,key=lambda z:(z[0],z[1]))
        if best[1]==min(grid):c=min(grid)/10
        elif best[1]==max(grid):c=max(grid)*10
        else:break
        grid.append(c);candidate(c)
    best=min(fits,key=lambda z:(z[0],z[1]))
    return best[2],best[3],{'validation_loss':best[0],'selected_C':best[1],
           'boundary_after_extension':best[1] in [min(grid),max(grid)],'trials':trials}

def run(fold):
    out=DATA/f'final_controls_fold{fold}';out.mkdir(exist_ok=True)
    if (out/'LOCK.json').exists():raise RuntimeError('Existing control run')
    screen=json.loads((DATA/'AE_INITIALIZATION_SCREEN.json').read_text());assert screen['flagged']>0
    save(out/'LOCK.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'hashes':{p.name:digest(p) for p in [Path(__file__),ROOT/'FINAL_CONTROL_PROTOCOL.md',ROOT/'run_hao_readouts.py',ROOT/'gpu_logistic.py']}})
    meta=np.load(DATA/'metadata.npz');x=sparse.load_npz(DATA/'log_tcells.npz')
    ci={c:i for i,c in enumerate(meta['cell_id'])};gi={g:i for i,g in enumerate(meta['gene_id'])}
    split=np.load(DATA/f'readouts_fold{fold}/split_seed0.npz')
    rep=np.array([ci[c] for c in split['representation_cells']]);probe=np.array([ci[c] for c in split['classifier_cells']])
    train=np.sort(np.r_[rep,probe]);val=np.array([ci[c] for c in split['validation_cells']]);test=np.array([ci[c] for c in split['test_cells']])
    genes=np.array([gi[g] for g in split['genes']])
    raw=[x[r][:,genes].toarray() for r in [train,val,test]]
    pc=np.load(DATA/f'pca_refined_fold{fold}/pca_seed0.npz')
    aa=torch.as_tensor(x[rep][:,genes].toarray(),device='cuda');vv=torch.as_tensor(raw[1],device='cuda')
    for width in [20,50]:
        selection=json.loads((DATA/f'ae_fold{fold}/selection_ae_seed0_width{width}.json').read_text())
        state,info=warm_fit(aa,vv,meta['donor'][val],pc['components'][:width],pc['mean'],selection['selected_rate'])
        torch.save(state,out/f'warm_AE{width}.pt');save(out/f'warm_selection_AE{width}.json',info)
        print('WARM_AE_COMPLETE',fold,width,info['selected_epoch'],flush=True)
    del aa,vv
    results=[]
    for name in ['expression','PCA20','PCA50','AE20','AE50','warmAE20','warmAE50']:
        if name=='expression':z=raw
        elif name.startswith('PCA'):
            width=int(name[3:]);w=pc['components'][:width]
            z=[v@w.T-pc['mean']@w.T for v in raw]
        else:
            width=int(name.split('AE')[1])
            path=out/f'warm_AE{width}.pt' if name.startswith('warm') else DATA/f'ae_fold{fold}/ae_seed0_width{width}.pt'
            state=torch.load(path,map_location='cpu',weights_only=True);w=state['W'].numpy()
            z=[v@w.T for v in raw]
        variable=z[0].var(0)>0;scaler=StandardScaler().fit(z[0][:,variable])
        a,b,c=[np.ascontiguousarray(scaler.transform(v[:,variable]),dtype=np.float32) for v in z]
        np.savez_compressed(out/f'scale_{name}.npz',variable=variable,mean=scaler.mean_,scale=scaler.scale_)
        for target in ['MAIT','gdT']:
            y=(meta['celltype.l2'][train]==target).astype(int);yv=(meta['celltype.l2'][val]==target).astype(int)
            for family in (['MLP','logistic'] if name.startswith('warm') else ['MLP']):
                stem=f'{name}_{target}_{family}'
                if family=='MLP':
                    model,info=fit_nn(a,y,np.ones(len(a),dtype=np.float32),b,yv,meta['donor'][val],0)
                    torch.save(model.state_dict(),out/f'model_{stem}.pt')
                else:
                    w,intercept,info=linear(a,y,b,yv,meta['donor'][val])
                    np.savez_compressed(out/f'model_{stem}.npz',coef=w,intercept=intercept)
                save(out/f'selection_{stem}.json',info)
                if family=='MLP':
                    p=predict_nn(model,c);del model
                else:p=expit(c@w+intercept)
                yt=(meta['celltype.l2'][test]==target).astype(int)
                np.savez_compressed(out/f'predictions_{stem}.npz',cell_id=meta['cell_id'][test],donor=meta['donor'][test],y=yt,p=p)
                row={'fold':fold,'seed':0,'representation':name,'target':target,'family':family,
                     'training_labels':len(train),'validation_loss':info['validation_loss'],
                     'test':test_scores(yt,p,meta['donor'][test])}
                results.append(row);save(out/'PROGRESS.json',results)
                print('CONTROL_READOUT',fold,name,target,family,flush=True)
        del a,b,c,z
    save(out/'RESULTS.json',results);print('FINAL_CONTROLS_COMPLETE',fold,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--folds',type=int,nargs='+',required=True);args=p.parse_args()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    with threadpool_limits(4):
        for fold in args.folds:run(fold)
