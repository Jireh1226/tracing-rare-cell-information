"""Exact-prefix CPU replays with full optimizer/RNG capture, then extension."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'amendment_v2'))
import numpy as np
import torch
from scipy import sparse
from threadpoolctl import threadpool_limits
from common import digest,guard,now,save
from train_ae import reconstruct_loss
from study_core import TiedAE,seed_all,squared_loss


def fit(root, fit_info, epochs=1600):
    root=Path(root);f,s,c=fit_info['fold'],fit_info['seed'],fit_info['condition']
    dest=root/f'amendment_v3/temporal/f{f}_s{s}_{c}'
    if (dest/'result.json').exists():return json.loads((dest/'result.json').read_text())
    if dest.exists():raise RuntimeError(f'Preserve partial trajectory: {dest}')
    dest.mkdir(parents=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    with threadpool_limits(limits=1):
        folder=root/f'data/processed/fold_{f}';x=sparse.load_npz(folder/'expression_log1p.npz')
        parts=np.load(folder/'partitions.npz');sample=np.load(folder/f'samples_seed_{s}.npz')
        rows=(np.load(root/f'amendment_v2/zero/f{f}_s{s}_samples.npz')['zero'] if c=='zero' else sample[c])
        weights=sample['weights'] if c=='weighted' else None
        original=root/fit_info['run']
        old_history=[json.loads(line) for line in (original/'history.jsonl').read_text().splitlines()]
        save(dest/'config.json',dict(utc=now(),fit=fit_info,epochs=epochs,device='cpu',threads=1,
            lr=.001,batch=512,original=str(original.relative_to(root)),spec_sha256=digest(HERE/'TEMPORAL_SPEC.md'),
            script_sha256=digest(__file__)))
        seed_all(s)
        xt=torch.as_tensor(np.asarray(x[rows].toarray(),dtype=np.float32))
        xv=torch.as_tensor(np.asarray(x[parts['validation']].toarray(),dtype=np.float32))
        wt=None if weights is None else torch.as_tensor(weights,dtype=torch.float32)
        model=TiedAE(xt.shape[1],8,True)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        order_rng=np.random.default_rng(s+70000)
        checkpoints={0,25,50,100,200,400,800,1200,1600}
        start=time.monotonic();verified=[]
        for epoch in range(epochs+1):
            grad=None
            if epoch:
                order=order_rng.permutation(len(xt))
                for k in range(0,len(xt),512):
                    idx=torch.as_tensor(order[k:k+512])
                    optimizer.zero_grad(set_to_none=True)
                    loss=squared_loss(model(xt[idx]),xt[idx],None if wt is None else wt[idx])
                    if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                    loss.backward()
                    for parameter in model.parameters():
                        if not torch.isfinite(parameter.grad).all():raise FloatingPointError('Nonfinite gradient')
                    optimizer.step()
                grad=float(torch.sqrt(sum((p.grad**2).sum() for p in model.parameters())))
            train=reconstruct_loss(model,xt,wt);validation=reconstruct_loss(model,xv)
            if epoch<=400:
                old=old_history[epoch]
                assert train==old['train_mse'] and validation==old['validation_mse'],f'Prefix loss mismatch {epoch}'
                assert grad==old['last_batch_gradient_norm'],f'Prefix gradient mismatch {epoch}'
            record=dict(epoch=epoch,train_mse=train,validation_mse=validation,last_batch_gradient_norm=grad,
                seconds=time.monotonic()-start)
            with (dest/'history.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            if epoch in checkpoints:
                W,b=model.W.detach().numpy(),model.b.detach().numpy()
                if epoch<=400:
                    old=np.load(original/f'checkpoint_{epoch:04d}.npz')
                    np.testing.assert_array_equal(W,old['W']);np.testing.assert_array_equal(b,old['b'])
                    verified.append(epoch)
                np.savez_compressed(dest/f'checkpoint_{epoch:04d}.npz',W=W,b=b)
                torch.save(dict(epoch=epoch,model=model.state_dict(),optimizer=optimizer.state_dict(),
                    torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
                    minibatch_rng=order_rng.bit_generator.state),dest/f'training_state_{epoch:04d}.pt')
                save(dest/'progress.json',dict(**record,prefix_checkpoints=verified,status='running'))
                print(json.dumps(dict(fold=f,seed=s,condition=c,**record)),flush=True)
                if epoch==400:
                    save(dest/'PREFIX_VERIFIED.json',dict(utc=now(),checkpoints=verified,history_rows=401,
                        exact=True,seconds=time.monotonic()-start))
        result=dict(fold=f,seed=s,condition=c,model='relu',width=8,run=str(dest.relative_to(root)),
            epochs=epochs,seconds=time.monotonic()-start,prefix_exact=True,final_train_mse=train,
            final_validation_mse=validation)
        save(dest/'result.json',result);return result


def run(root):
    fits=[]
    for path in ['results/main_fits_v1/SUMMARY.json','amendment_v2/zero/SUMMARY.json']:
        fits+=json.loads((root/path).read_text())['fits']
    fits=[f for f in fits if f['width']==8 and f['model']=='relu'];assert len(fits)==60
    results=[];failures=[]
    # Each child runs one trajectory so Torch's interop settings are set once.
    with mp.get_context('spawn').Pool(processes=4,maxtasksperchild=1) as pool:
        pending=[(f,pool.apply_async(fit,(str(root),f))) for f in fits]
        while pending:
            ready=[pair for pair in pending if pair[1].ready()]
            for f,future in ready:
                try:results.append(future.get())
                except Exception as exc:failures.append({'fit':f,'error':repr(exc)})
                pending.remove((f,future))
                save(HERE/'temporal/STATUS.json',dict(utc=now(),completed=len(results),failed=failures,total=60))
            if pending:time.sleep(5)
    save(HERE/'temporal/SUMMARY.json',dict(utc=now(),status='complete' if not failures else 'failed',fits=results,failures=failures))


def launch(root):
    folder=HERE/'temporal';folder.mkdir(exist_ok=True)
    if (folder/'job.json').exists():raise RuntimeError('Inspect existing job, do not duplicate')
    save(folder/'PRE_RUN_MANIFEST.json',dict(utc=now(),sources={p.name:digest(p) for p in
        [HERE/'TEMPORAL_SPEC.md',Path(__file__),Path(reconstruct_loss.__code__.co_filename),
         Path(squared_loss.__code__.co_filename)]},geometry_stability_tolerance=.0004863640149652737))
    with (folder/'controller.log').open('a') as log:
        p=subprocess.Popen([sys.executable,str(__file__),'--root',str(root),'run'],cwd=root,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(folder/'job.json',dict(pid=p.pid,utc=now(),root=str(root)))
    print(json.dumps({'pid':p.pid,'status':'launched'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('mode',choices=['launch','run']);a=p.parse_args();root=guard(a.root)
    (launch if a.mode=='launch' else run)(root)
