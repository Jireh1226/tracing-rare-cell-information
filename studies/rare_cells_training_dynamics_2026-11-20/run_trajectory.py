"""Instrumented replay, not a new hyperparameter search. See PROTOCOL.md."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='4'
import sys,time,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
ROOT=Path('/work/rare-cell-study')
HERE=ROOT/'rare_cells_training_dynamics_2026-11-20'
REVIEW=ROOT/'claude_review_20261118'
sys.path.insert(0,str(REVIEW/'scripts'))
from common import fold,meta,marker_index,GDT,DATA,RAR
from f_weighted_large import make_sample
EPOCHS=[0,1,2,5,10,20,40,60,80,100,150,200,300,400]
PARTNERS=['KLRC1','CD8A','CD8B','TRGC1','TRDV1','TRGV9','TRDV2','TRDC']

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for s in iter(lambda:f.read(1024*1024),b''):h.update(s)
    return h.hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def observe(w,b,groups,mk,partner,epoch):
    norms=np.linalg.norm(w,axis=0); rows=[]
    for j,gene in zip(mk,GDT):
        n=float(norms[j]);u=w[:,j]/n;loads=u@w;dots=w[:,j]@w
        cos=np.divide(loads,norms,out=np.zeros_like(loads),where=norms>0)
        r={'epoch':epoch,'gene':gene,'norm':n,'dimensionality':float(n**4/np.sum(dots*dots)),
           'max_abs_cosine_other':float(np.max(np.abs(np.delete(cos,j)))),
           'partner_cosines':{name:float(cos[l]) for name,l in partner.items() if l!=j},'groups':{}}
        for name,(x,donors) in groups.items():
            y=x[:,j].toarray().ravel().astype(float)
            raw=np.asarray(x@dots).ravel()+b[j]; own=y*n*n;other=raw-own-b[j]
            out=np.maximum(raw,0); vals=[]
            for d in np.unique(donors):
                t=donors==d;a=own[t]/n;c=other[t]/n
                vals.append({'donor':str(d),'n':int(t.sum()),'mse':float(np.mean((out[t]-y[t])**2)),
                             'zero_fraction':float(np.mean(out[t]==0)), 'own_mean':float(own[t].mean()),
                             'other_mean':float(other[t].mean()),'bias':float(b[j]),
                             'own_variance':float(np.var(a)),'context_variance':float(np.var(c)),
                             'own_context_covariance':float(np.mean((a-a.mean())*(c-c.mean())))})
            r['groups'][name]=vals
        rows.append(r)
    return rows

def main(folds):
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    m=meta();lab=m['celltype.l2'];don=m['donor']
    for f in folds:
        dest=HERE/f'output/fold{f}';dest.mkdir(parents=True,exist_ok=False)
        ix,_,x,symbols=fold(f);mk=marker_index(symbols,GDT)
        idx=make_sample(f,lab,don)
        source=REVIEW/'out'
        sample=source/f'pca_large/sample_fold{f}.npz'
        assert np.array_equal(np.load(sample)['cell_id'],m['cell_id'][idx])
        tg=ix['training'][lab[ix['training']]=='gdT'];seen=np.isin(tg,idx)
        gi={'fitted_target':tg[seen],'unseen_fitting_target':tg[~seen],
            'validation_target':ix['validation'][lab[ix['validation']]=='gdT'],
            'test_target':ix['test'][lab[ix['test']]=='gdT']}
        groups={k:(x[v].astype(float),don[v]) for k,v in gi.items()}
        partner={g:int(np.flatnonzero(symbols==g)[0]) for g in PARTNERS if np.sum(symbols==g)==1}
        files=[Path(__file__),HERE/'PROTOCOL.md',DATA/'log_tcells.npz',DATA/'metadata.npz',
               RAR/f'fold{f}/split.npz',sample,REVIEW/'scripts/common.py',REVIEW/'scripts/f_weighted_large.py']
        for cond in ['low','weighted']:
            files += [source/f'pca_large/fold{f}_{cond}.npz',source/f'models_large/fold{f}_relu_{cond}.npz']
        hashes={str(p):sha(p) for p in files}
        save(dest/'BEFORE_FITTING.json',{'utc':datetime.now(timezone.utc).isoformat(),'source_hashes':hashes,
                                       'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'epochs':EPOCHS})
        a=torch.as_tensor(x[idx].toarray(),device='cuda')
        historical=json.loads((source/f'F_weighted_large_relu_fold{f}.json').read_text())
        allrows=[];audits=[]
        for cond in ['low','weighted']:
            start=time.monotonic();cp=dest/cond;cp.mkdir()
            p=np.load(source/f'pca_large/fold{f}_{cond}.npz')
            w0=p['components'].astype(float);mu=p['mean'].astype(float)
            w=torch.nn.Parameter(torch.as_tensor(w0,dtype=torch.float32,device='cuda'))
            b=torch.nn.Parameter(torch.as_tensor(mu-w0.T@(w0@mu),dtype=torch.float32,device='cuda'))
            wts=torch.as_tensor(p['weights'],dtype=torch.float32,device='cuda')
            t=lab[idx]=='gdT';assert t.sum()==140
            assert np.isclose(p['weights'][t].sum()/p['weights'].sum(),.005 if cond=='low' else .05)
            opt=torch.optim.Adam([w,b],lr=3e-4)
            torch.manual_seed(0);torch.cuda.manual_seed_all(0)
            observed=[]
            for epoch in range(401):
                if epoch in EPOCHS:
                    # Observations and checkpoint writes consume no training RNG.
                    cpu_rng=torch.get_rng_state().clone();gpu_rng=torch.cuda.get_rng_state().clone()
                    wn=w.detach().cpu().numpy().astype(float);bn=b.detach().cpu().numpy().astype(float)
                    np.savez_compressed(cp/f'epoch{epoch:03}.npz',W=wn.astype(np.float32),b=bn.astype(np.float32))
                    rs=observe(wn,bn,groups,mk,partner,epoch)
                    for r in rs:r.update(fold=f,condition=cond)
                    observed.extend(rs)
                    assert torch.equal(cpu_rng,torch.get_rng_state()) and torch.equal(gpu_rng,torch.cuda.get_rng_state())
                    save(cp/'TRAJECTORY.json',observed)
                    print('CHECKPOINT',f,cond,epoch,round(time.monotonic()-start,1),flush=True)
                if epoch==400:break
                for bi in torch.randperm(len(a),device='cuda').split(1024):
                    opt.zero_grad(set_to_none=True)
                    pred=((a[bi]@w.T)@w+b).relu()
                    (((pred-a[bi])**2).mean(1)*wts[bi]).mean().backward()
                    opt.step()
            old=np.load(source/f'models_large/fold{f}_relu_{cond}.npz')
            wd=float(np.linalg.norm(wn-old['W'])/np.linalg.norm(old['W']))
            bd=float(np.linalg.norm(bn-old['b'])/max(1,np.linalg.norm(old['b'])))
            comparison=[];original=next(r for r in historical if r['condition']==cond)
            for entry in original['curve']:
                ep=entry['epoch'];rs=[r for r in observed if r['epoch']==ep]
                for newkey,oldkey in [('fitted_target','fitted_target'),('unseen_fitting_target','unseen_fitting_donor_target'),('validation_target','validation_target'),('test_target','test_target')]:
                    value=float(np.mean([np.mean([d['mse'] for d in r['groups'][newkey]]) for r in rs]))
                    expected=entry['errors'][oldkey]['marker_mse'];delta=abs(value-expected)
                    comparison.append({'epoch':ep,'group':newkey,'observed':value,'original':expected,'abs_difference':delta,
                                       'matched':bool(delta<=max(1e-4,.001*abs(expected)))})
            audit={'condition':cond,'weight_relative_difference':wd,'bias_relative_difference':bd,
                   'old_metric_replay':comparison,'seconds':time.monotonic()-start,
                   'status':'matched' if wd<=1e-4 and bd<=1e-4 and all(v['matched'] for v in comparison) else 'investigate'}
            save(cp/'REPLAY_AUDIT.json',audit);audits.append(audit);allrows.extend(observed)
            print('REPLAY',f,cond,audit['status'],wd,bd,flush=True)
        assert all(sha(p)==h for p,h in hashes.items())
        save(dest/'TRAJECTORY.json',allrows)
        save(dest/'AUDIT.json',{'source_hashes_unchanged':True,'replays':audits,
                               'status':'passed' if all(v['status']=='matched' for v in audits) else 'investigate'})
        del a;torch.cuda.empty_cache()
    print('COMPLETE',folds,flush=True)

if __name__=='__main__':main([int(f) for f in sys.argv[1:]])
