"""Paired, selective-output objectives. Fitter accepts no held-out test arrays."""
import argparse
import copy
import json
import random
import os
import time
from pathlib import Path
import sys
import numpy as np
import torch
from scipy import sparse

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'scripts'));sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from study_core import TiedAE,seed_all,squared_loss
from common import guard,digest,save,now


def objective(pred,truth,row_weights,marker_mask,m,c):
    error=(pred-truth).square()
    if m==0 and c==0:return error.mean(1).mean()
    if m==1 and c==1:return (error.mean(1)*row_weights).mean()
    selected=marker_mask if m else ~marker_mask
    # All G outputs retain one common denominator; only selected entries change.
    return error.mean()+((row_weights-1)*error[:,selected].sum(1)/error.shape[1]).mean()


def capture(model,opt,order_rng,epoch):
    return dict(epoch=epoch,model=copy.deepcopy(model.state_dict()),optimizer=copy.deepcopy(opt.state_dict()),
        order_rng=copy.deepcopy(order_rng.bit_generator.state),python_rng=random.getstate(),
        numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore(state,model,opt,order_rng):
    model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer'])
    order_rng.bit_generator.state=state['order_rng'];random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:torch.cuda.set_rng_state_all(state['cuda_rng'])


def one_epoch(model,opt,x,r,mask,m,c,order_rng,batch=512):
    order=order_rng.permutation(len(x))
    for start in range(0,len(x),batch):
        ix=torch.as_tensor(order[start:start+batch],device=x.device)
        opt.zero_grad(set_to_none=True)
        loss=objective(model(x[ix]),x[ix],r[ix],mask,m,c)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        loss.backward()
        for p in model.parameters():
            if not torch.isfinite(p.grad).all():raise FloatingPointError('Nonfinite gradient')
        opt.step()
    return __import__('hashlib').sha256(order.tobytes()).hexdigest()


def diagnostics(model,x,r,mask,m,c,batch=2048):
    sums=np.zeros(4)
    with torch.no_grad():
        for start in range(0,len(x),batch):
            end=min(len(x),start+batch);xx=x[start:end];pred=model(xx);err=(pred-xx).square()
            values=[objective(pred,xx,r[start:end],mask,m,c),err.mean(),
                    err[:,mask].mean(),err[:,~mask].mean()]
            sums+=np.array([float(t) for t in values])*(end-start)
    return dict(zip(['objective','unweighted_mse','marker_mse','other_mse'],(sums/len(x)).tolist()))


def objective_gradients(model,x,r,mask,batch=2048):
    vectors={};values={}
    for name,corner in [('base',(0,0)),('marker_increment',(1,0)),('other_increment',(0,1))]:
        model.zero_grad(set_to_none=True);total=0.
        for start in range(0,len(x),batch):
            end=min(len(x),start+batch);xx=x[start:end];pred=model(xx)
            loss=objective(pred,xx,r[start:end],mask,*corner)
            if name!='base':loss=loss-objective(pred,xx,r[start:end],mask,0,0)
            loss=loss*((end-start)/len(x));loss.backward();total+=float(loss.detach())
        vectors[name]=torch.cat([p.grad.detach().flatten() for p in model.parameters()])
        values[name]=dict(loss=total,gradient_norm=float(torch.linalg.vector_norm(vectors[name])))
    for a,b in [('base','marker_increment'),('base','other_increment'),('marker_increment','other_increment')]:
        denom=torch.linalg.vector_norm(vectors[a])*torch.linalg.vector_norm(vectors[b])
        values[a+'_vs_'+b]=float(torch.dot(vectors[a],vectors[b])/denom) if float(denom)>0 else None
    model.zero_grad(set_to_none=True)
    return values


def fit(x_train,x_validation,rows_weights,markers,seed,m,c,folder,metadata,gate=None):
    if (folder/'START.json').exists():raise RuntimeError('Preserve prior fit attempt')
    folder.mkdir(parents=True,exist_ok=True);seed_all(seed)
    xt=torch.as_tensor(x_train,dtype=torch.float32,device='cuda')
    xv=torch.as_tensor(x_validation,dtype=torch.float32,device='cuda')
    r=torch.as_tensor(rows_weights,dtype=torch.float32,device='cuda')
    mask=torch.zeros(xt.shape[1],dtype=torch.bool,device='cuda');mask[markers]=True
    model=TiedAE(xt.shape[1],8,True).to('cuda');opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng=np.random.default_rng(seed+70000)
    save(folder/'START.json',dict(utc=now(),seed=seed,marker_priority=m,other_priority=c,
         epochs=400,batch=512,lr=.001,metadata=metadata,device=torch.cuda.get_device_name(0),
         visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
         spec_sha256=digest(HERE/'OUTPUT_LOSS_SPEC.md'),script_sha256=digest(__file__)))
    start=time.monotonic();orders=[];history=[];startup=0.
    for epoch in range(401):
        if epoch:orders.append(one_epoch(model,opt,xt,r,mask,m,c,rng))
        if epoch%25==0:
            train=diagnostics(model,xt,r,mask,m,c)
            val=diagnostics(model,xv,torch.ones(len(xv),device='cuda'),mask,0,0)
            torch.cuda.synchronize()
            record=dict(epoch=epoch,seconds=time.monotonic()-start,training=train,validation=val)
            history.append(record);save(folder/'HISTORY.json',history)
            print(json.dumps(metadata|dict(m=m,c=c,epoch=epoch,seconds=record['seconds'])),flush=True)
        if epoch in [0,25,100,200,400]:
            np.savez_compressed(folder/f'checkpoint_{epoch:04d}.npz',
                W=model.W.detach().cpu().numpy(),b=model.b.detach().cpu().numpy())
            torch.save(capture(model,opt,rng,epoch),folder/f'state_{epoch:04d}.pt')
        if epoch in [0,400]:
            save(folder/f'OBJECTIVE_GRADIENTS_{epoch:04d}.json',objective_gradients(model,xt,r,mask))
        if epoch==0:startup=time.monotonic()-start
        if epoch==25 and gate is not None:
            # Includes synchronized evaluations/checkpoint IO and startup since epoch0.
            measured=time.monotonic()-start
            projected=2*(2*startup+(measured-startup)/25*400)*60
            save(gate,dict(utc=now(),estimated_grid_seconds=projected,cap_seconds=10800,
                          passed=bool(projected<=10800),observed_epochs=25,safety_multiplier=2,
                          startup_seconds=startup,measured_seconds=measured))
            if projected>10800:raise RuntimeError('Throughput gate exceeded; preserve partial fit')
    save(folder/'ORDER_HASHES.json',orders)
    save(folder/'RESULT.json',dict(status='complete',utc=now(),seconds=time.monotonic()-start,
        optimizer_steps=400*int(np.ceil(len(xt)/512)),final=history[-1],
        checkpoint_sha256=digest(folder/'checkpoint_0400.npz')))
    del xt,xv,r,mask,model,opt;torch.cuda.empty_cache()


def run(root):
    assert torch.cuda.is_available() and os.environ.get('CUDA_VISIBLE_DEVICES')=='1'
    torch.set_num_threads(2);torch.set_num_interop_threads(2)
    torch.cuda.set_per_process_memory_fraction(.25)
    out=HERE/'output_loss';out.mkdir(exist_ok=True)
    if (out/'START.json').exists():raise RuntimeError('Preserve existing grid; no implicit resume')
    import pandas as pd
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    paths=[HERE/'OUTPUT_LOSS_SPEC.md',Path(__file__),Path(TiedAE.forward.__code__.co_filename),Path(guard.__code__.co_filename),
           root/'data/raw/hca_observations.csv.gz']
    for f in range(3):
        folder=root/f'data/processed/fold_{f}'
        paths += [folder/n for n in ['expression_log1p.npz','partitions.npz','manifest.json']]
        paths += [folder/f'samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths};save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    runs=[]
    for f in range(3):
        folder=root/f'data/processed/fold_{f}';x=sparse.load_npz(folder/'expression_log1p.npz')
        part=np.load(folder/'partitions.npz');val=x[part['validation']].toarray()
        meta=json.loads((folder/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        assert len(markers)==20 and len(set(markers))==20
        for seed in range(5):
            sample=np.load(folder/f'samples_seed_{seed}.npz');rr=sample['low'];target=labels[rr]=='cDC2'
            assert len(rr)==20000 and target.sum()==100
            assert not np.isin(rr,np.r_[part['probe'],part['validation'],part['test']]).any()
            assert not set(donors[rr])&set(donors[part['test']])
            r=sample['weights'].astype(float)
            np.testing.assert_allclose(r,np.where(target,10.,.95/.995),atol=1e-7)
            np.testing.assert_allclose(r.mean(),1.,atol=1e-7)
            train=x[rr].toarray();pair=[]
            for m,c in [(0,0),(1,0),(0,1),(1,1)]:
                dest=out/f'f{f}_s{seed}_m{m}_c{c}'
                metadata=dict(fold=f,seed=seed,sample_sha256=digest(folder/f'samples_seed_{seed}.npz'))
                fit(train,val,r,markers,seed,m,c,dest,metadata,gate=out/'TIMING_GATE.json' if not runs else None)
                if pair:
                    first=pair[0]
                    for key in ['W','b']:np.testing.assert_array_equal(np.load(dest/'checkpoint_0000.npz')[key],np.load(first/'checkpoint_0000.npz')[key])
                    assert json.loads((dest/'ORDER_HASHES.json').read_text())==json.loads((first/'ORDER_HASHES.json').read_text())
                pair.append(dest);runs.append(dict(fold=f,seed=seed,m=m,c=c,run=str(dest.relative_to(root))))
                save(out/'PROGRESS.json',dict(utc=now(),completed=len(runs),total=60,runs=runs))
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),runs=runs,input_hashes=hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(guard(p.parse_args().root))
