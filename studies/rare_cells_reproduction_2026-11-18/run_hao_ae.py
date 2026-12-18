"""Validation-selected tied AE follow-up, reusing locked donor/readout splits."""
import os
for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(name, '4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from datetime import datetime, timezone
import time
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from benchmark_hao_ae import TiedAE
from run_hao_readouts import digest, save, sampling_weights, fit_logistic, fit_nn, predict_nn, test_scores

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'output/hao'

@torch.no_grad()
def mse(model, x, donors=None):
    per = torch.cat([((model(b)-b)**2).mean(1) for b in x.split(2048)]).cpu().numpy()
    return float(per.mean()) if donors is None else float(np.mean([per[donors == d].mean() for d in np.unique(donors)]))

def fit_ae(x, v, vd, width, rate, seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = TiedAE(x.shape[1], width).cuda()
    opt = torch.optim.Adam(model.parameters(), lr=rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=.5, patience=5, threshold=1e-4, min_lr=1e-5)
    best_loss, best_epoch, state = np.inf, 0, None
    curve, cap = [], 200
    start = time.monotonic()
    for epoch in range(1, 401):
        perm = torch.randperm(len(x), device='cuda')
        total = 0.
        for idx in perm.split(1024):
            opt.zero_grad(set_to_none=True)
            loss = ((model(x[idx])-x[idx])**2).mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite reconstruction objective')
            loss.backward()
            last_grad = float(torch.sqrt(sum((p.grad**2).sum() for p in model.parameters())).item())
            opt.step()
            total += loss.item()*len(idx)
        train_loss = total/len(x)
        scheduler.step(train_loss)
        if epoch % 5 == 0 or epoch == 1:
            val_loss = mse(model, v, vd)
            curve.append({'epoch': epoch, 'train_mse': train_loss, 'validation_donor_mse': val_loss,
                          'last_minibatch_gradient_norm': last_grad, 'learning_rate':opt.param_groups[0]['lr']})
            if val_loss < best_loss - 1e-8:
                best_loss, best_epoch = val_loss, epoch
                state = {k: t.detach().cpu().clone() for k,t in model.state_dict().items()}
            if epoch >= 40 and epoch-best_epoch >= 30:
                break
        if epoch == 200:
            if best_epoch >= 180:
                cap = 400
                for g in opt.param_groups:
                    g['lr'] = max(1e-5, g['lr']/2)
            else:
                break
    assert state is not None
    model.load_state_dict(state)
    return model, {'initial_learning_rate': rate, 'selected_epoch': best_epoch,
                   'epochs': epoch, 'cap': cap, 'validation_mse': best_loss,
                   'late_checkpoint_at_cap': epoch == cap and best_epoch >= cap-20,
                   'seconds':time.monotonic()-start, 'curve':curve}

@torch.no_grad()
def encode(model, x):
    return np.concatenate([(torch.as_tensor(x[i:i+2048], device='cuda') @ model.W.T).cpu().numpy()
                           for i in range(0, len(x), 2048)])

def run_fold(fold):
    out = DATA/f'ae_fold{fold}'
    out.mkdir(exist_ok=True)
    if (out/'LOCK.json').exists():
        raise RuntimeError('Existing AE run; refusing overwrite')
    previous = DATA/f'readouts_fold{fold}'
    assert (previous/'RESULTS.json').exists()
    save(out/'LOCK.json', {'utc':datetime.now(timezone.utc).isoformat(),
        'hashes':{p.name:digest(p) for p in [Path(__file__), ROOT/'HAO_AE_PROTOCOL.md',
                 ROOT/'HAO_EXPERIMENT_PROTOCOL.md', ROOT/'run_hao_readouts.py', ROOT/'benchmark_hao_ae.py']},
        'upstream_lock_sha256':digest(previous/'LOCK.json'),
        'gpu':torch.cuda.get_device_name(0)})
    meta = np.load(DATA/'metadata.npz')
    ids = {c:i for i,c in enumerate(meta['cell_id'])}
    gids = {g:i for i,g in enumerate(meta['gene_id'])}
    x = sparse.load_npz(DATA/'log_tcells.npz')
    chosen, results = {}, []
    for seed in range(3):
        split = np.load(previous/f'split_seed{seed}.npz')
        rep, probe, val, test = [np.array([ids[c] for c in split[k]]) for k in
                                ['representation_cells','classifier_cells','validation_cells','test_cells']]
        genes = np.array([gids[g] for g in split['genes']])
        a = x[rep][:,genes].toarray()
        mu = a.mean(0)
        train_tensor = torch.as_tensor(a,device='cuda')
        del a
        xp, xv, xt = [x[idx][:,genes].toarray() for idx in [probe,val,test]]
        val_tensor = torch.as_tensor(xv,device='cuda')
        for width in [20,50]:
            trials, models = [], []
            rates = [.0003,.001,.003] if seed == 0 else [chosen[width]]
            def candidate(rate):
                model, info = fit_ae(train_tensor, val_tensor, meta['donor'][val], width, rate, seed)
                trials.append(info)
                models.append({k:t.detach().cpu().clone() for k,t in model.state_dict().items()})
                print('AE_CANDIDATE',fold,seed,width,rate,info['selected_epoch'],info['seconds'],flush=True)
            for rate in rates:
                candidate(rate)
            j = min(range(len(trials)),key=lambda j:(trials[j]['validation_mse'],trials[j]['initial_learning_rate']))
            if seed == 0 and trials[j]['initial_learning_rate'] in [min(rates),max(rates)]:
                rate = min(rates)/3 if trials[j]['initial_learning_rate'] == min(rates) else max(rates)*3
                rates.append(rate); candidate(rate)
                j = min(range(len(trials)),key=lambda j:(trials[j]['validation_mse'],trials[j]['initial_learning_rate']))
            chosen[width] = trials[j]['initial_learning_rate']
            model = TiedAE(len(genes),width).cuda(); model.load_state_dict(models[j])
            torch.save(models[j],out/f'ae_seed{seed}_width{width}.pt')
            selection = {'selected_trial':j,'trials':trials,'selected_rate':chosen[width],
                         'boundary': seed == 0 and chosen[width] in [min(rates),max(rates)]}
            save(out/f'selection_ae_seed{seed}_width{width}.json',selection)
            np.savez_compressed(out/f'gene_norms_seed{seed}_width{width}.npz',
                                gene_id=meta['gene_id'][genes],norm=np.linalg.norm(models[j]['W'].numpy(),axis=0))
            z = [encode(model,v) for v in [xp,xv,xt]]
            variable = z[0].var(0)>0
            scaler = StandardScaler().fit(z[0][:,variable])
            pp,vv,tt = [np.ascontiguousarray(scaler.transform(v[:,variable]),dtype=np.float32) for v in z]
            np.savez_compressed(out/f'scale_seed{seed}_width{width}.npz',variable=variable,mean=scaler.mean_,scale=scaler.scale_)
            reconstruct = {}
            with torch.no_grad():
                for donor in np.unique(meta['donor'][test]):
                    xx = xt[meta['donor'][test]==donor]
                    reconstruct[donor] = {'ae_mse':mse(model,torch.as_tensor(xx,device='cuda')),
                        'mean_predictor_mse':float(np.mean((xx-mu)**2))}
            save(out/f'reconstruction_seed{seed}_width{width}.json',reconstruct)
            for target in ['MAIT','gdT']:
                y = (meta['celltype.l2'][probe]==target).astype(int)
                yv = (meta['celltype.l2'][val]==target).astype(int)
                w = sampling_weights(y,np.mean(meta['celltype.l2'][np.r_[rep,probe]]==target))
                for family in ['logistic','MLP']:
                    if family == 'logistic':
                        classifier, info = fit_logistic(pp,y,w,vv,yv,meta['donor'][val])
                    else:
                        classifier, info = fit_nn(pp,y,w,vv,yv,meta['donor'][val],seed)
                    stem = f'{seed}_AE{width}_{target}_{family}'
                    save(out/f'selection_{stem}.json',info)
                    if family == 'logistic':
                        np.savez_compressed(out/f'model_{stem}.npz',coef=classifier.coef_,intercept=classifier.intercept_)
                        p = classifier.predict_proba(tt)[:,1]
                    else:
                        torch.save(classifier.state_dict(),out/f'model_{stem}.pt')
                        p = predict_nn(classifier,tt)
                    yt = (meta['celltype.l2'][test]==target).astype(int)
                    np.savez_compressed(out/f'predictions_{stem}.npz',cell_id=meta['cell_id'][test],
                                        donor=meta['donor'][test],y=yt,p=p)
                    row = {'fold':fold,'seed':seed,'representation':f'AE{width}','target':target,
                           'family':family,'validation_loss':info['validation_loss'],
                           'test':test_scores(yt,p,meta['donor'][test])}
                    results.append(row); save(out/'PROGRESS.json',results)
                    print('READOUT_DONE',fold,seed,width,target,family,flush=True)
                    del classifier
            del model,models,z,pp,vv,tt
        del train_tensor,val_tensor,xp,xv,xt
    save(out/'RESULTS.json',results)
    print('AE_FOLD_COMPLETE',fold,flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--folds',nargs='+',type=int,required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    with threadpool_limits(4):
        for fold in args.folds:
            run_fold(fold)
