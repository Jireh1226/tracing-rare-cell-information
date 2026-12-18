"""Auditable tied-AE fitter. Test arrays are never accepted by this function."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from build_raw_cache import save_json, sha256
from study_core import TiedAE, seed_all, squared_loss


def reconstruct_loss(model, x, weights=None, batch=2048):
    total = 0.0
    with torch.no_grad():
        for start in range(0,len(x),batch):
            end = min(len(x),start+batch)
            value = squared_loss(model(x[start:end]),x[start:end],None if weights is None else weights[start:end])
            total += float(value)*(end-start)
    return total/len(x)


def fit_ae(x_train, x_validation, width, seed, relu, folder,
           weights=None, epochs=400, lr=.001, batch=512, device='cuda', metadata=None):
    folder = Path(folder)
    result_path = folder/'result.json'
    if result_path.exists():
        raise RuntimeError(f'Fit already recorded: {folder}')
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'config.json').exists():
        raise RuntimeError(f'Incomplete previous attempt exists: {folder}; preserve it')
    seed_all(seed)
    if device=='cuda':
        torch.cuda.set_per_process_memory_fraction(.25)
        torch.cuda.reset_peak_memory_stats()
    config = {'width':width,'seed':seed,'relu':relu,'epochs':epochs,'lr':lr,'batch':batch,
              'device':device,'train_shape':list(x_train.shape),'validation_shape':list(x_validation.shape),
              'optimizer':'Adam; default betas/eps; weight_decay=0',
              'checkpoint':'minimum unweighted validation MSE; earliest exact tie',
              'source_hashes':{p.name:sha256(p) for p in [Path(__file__),Path(__file__).with_name('study_core.py')]},
              'metadata':metadata or {}}
    save_json(folder/'config.json',config)
    xt = torch.as_tensor(np.asarray(x_train,dtype=np.float32),device=device)
    xv = torch.as_tensor(np.asarray(x_validation,dtype=np.float32),device=device)
    wt = None if weights is None else torch.as_tensor(weights,dtype=torch.float32,device=device)
    model = TiedAE(xt.shape[1],width,relu).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=lr)
    order_rng = np.random.default_rng(seed+70000)
    best = float('inf')
    best_epoch = -1
    best_arrays = None
    history = []
    start_time = time.monotonic()
    for epoch in range(epochs+1):
        grad_norm = None
        if epoch:
            order = order_rng.permutation(len(xt))
            for start in range(0,len(xt),batch):
                index = torch.as_tensor(order[start:start+batch],device=device)
                optimizer.zero_grad(set_to_none=True)
                loss = squared_loss(model(xt[index]),xt[index],None if wt is None else wt[index])
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()
                for parameter in model.parameters():
                    if not torch.isfinite(parameter.grad).all():
                        raise FloatingPointError('Nonfinite gradient')
                optimizer.step()
            grad_norm = float(torch.sqrt(sum((p.grad**2).sum() for p in model.parameters())))
        train_loss = reconstruct_loss(model,xt,wt)
        val_loss = reconstruct_loss(model,xv)
        if not np.isfinite([train_loss,val_loss]).all():
            raise FloatingPointError('Nonfinite evaluation loss')
        if val_loss < best:
            best,best_epoch = val_loss,epoch
            best_arrays = {'W':model.W.detach().cpu().numpy().copy(),'b':model.b.detach().cpu().numpy().copy()}
        record = {'epoch':epoch,'train_mse':train_loss,'validation_mse':val_loss,
                  'last_batch_gradient_norm':grad_norm,'seconds':time.monotonic()-start_time}
        history.append(record)
        with (folder/'history.jsonl').open('a') as f:
            f.write(json.dumps(record)+'\n')
        if epoch in {0,25,50,100,200,400,epochs}:
            np.savez_compressed(folder/f'checkpoint_{epoch:04d}.npz',W=model.W.detach().cpu().numpy(),b=model.b.detach().cpu().numpy())
            print(json.dumps({'fit':folder.name,**record}),flush=True)
    np.savez_compressed(folder/'selected.npz',**best_arrays)
    result = {'best_epoch':best_epoch,'best_validation_mse':best,
              'selected_train_mse':history[best_epoch]['train_mse'],
              'final_train_mse':history[-1]['train_mse'],'final_validation_mse':history[-1]['validation_mse'],
              'seconds':time.monotonic()-start_time,'steps':epochs*int(np.ceil(len(xt)/batch)),
              'peak_torch_allocated_mib':torch.cuda.max_memory_allocated()/1024**2 if device=='cuda' else None,
              'selected_sha256':sha256(folder/'selected.npz'),'config_sha256':sha256(folder/'config.json')}
    save_json(result_path,result)
    del xt,xv,wt,model,optimizer
    if device=='cuda':
        torch.cuda.empty_cache()
    return result
