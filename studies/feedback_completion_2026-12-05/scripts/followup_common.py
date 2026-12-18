"""Shared definitions for the authorized feedback follow-up; old artifacts are read-only."""
import hashlib
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '4')
import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
FW = ROOT / 'framework_groundtruth_2026-12-04'
sys.path.insert(0, str(FW / 'scripts'))
DIM = 50
FPR_BUDGETS = (.01, .001)

def utc(): return datetime.now(timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()
def write_json(p,obj):
    p=Path(p)
    assert p.resolve().is_relative_to(HERE)
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def log(event, **values):
    line=json.dumps({'utc':utc(),'event':event,**values},allow_nan=False)+'\n'
    fd=os.open(HERE/'RUN_LOG.jsonl',os.O_WRONLY|os.O_APPEND|os.O_CREAT,0o600)
    try: os.write(fd,line.encode())
    finally: os.close(fd)
def unit_name(pop,fold,draw): return f'{pop}_fold{fold}_draw{draw}'

def load_context(pop,fold):
    import fw
    if pop in ['Vd2','MAIT']:
        from common import meta,fold as get_fold,marker_index
        m=meta(); ix,_,x,symbols=get_fold(fold)
        with np.load(FW/'stage2/labels_protein.npz') as a:
            assert np.array_equal(a['cell_id'],m['cell_id'])
            labels=a[pop].astype(bool)
        group=m['donor']; markers=marker_index(symbols,fw.PANELS[pop]); stage=2
        conditions=('A','AW'); dims=(5,10,25,50,100,200)
        source=lambda draw: FW/f'stage2/fits/{pop}_fold{fold}_draw{draw}'
        ref=FW/f'stage2/reference/{pop}_fold{fold}.json'
    else:
        assert pop=='cDC2'
        import s3_common as s3
        x,m=s3.load(); ix=s3.fold_rows(m,fold); labels=s3.target_labels().astype(bool)
        group=m['batch']; markers=s3.marker_index(m['gene_symbol']); stage=3
        conditions=('N','W');dims=(5,10,50,200)
        source=lambda draw: FW/f'stage3/fits/{s3.unit_name(fold,draw)}'
        ref=FW/f'stage3/reference/{s3.SITES[fold]}.json'
    for a,b in [('training','validation'),('training','test'),('validation','test')]:
        assert not set(ix[a]) & set(ix[b])
        assert not set(group[ix[a]]) & set(group[ix[b]])
    return {'pop':pop,'fold':fold,'x':x,'meta':m,'ix':ix,'labels':labels,'groups':group,
            'markers':markers,'stage':stage,'conditions':conditions,'dims':dims,'source':source,'reference':ref}

def source_model(ctx,draw,condition):
    p=ctx['source'](draw)/f'models_{condition}.npz'
    with np.load(p) as a: model={k:a[k].copy(order='K') for k in a.files}
    return model,p

def select_threshold(negative_scores,budget):
    a=np.asarray(negative_scores,float)
    assert a.ndim==1 and len(a)>0 and np.isfinite(a).all() and 0<=budget<1
    allowed=int(np.floor(budget*len(a)))
    excluded=np.sort(a)[len(a)-allowed-1]
    threshold=float(np.nextafter(excluded,np.inf))
    assert int((a>=threshold).sum())<=allowed
    return threshold,allowed

def counts(y,p,threshold):
    y=np.asarray(y,bool); hit=np.asarray(p)>=threshold
    tp=int((hit&y).sum()); fn=int((~hit&y).sum())
    fp=int((hit&~y).sum()); tn=int((~hit&~y).sum())
    return {'TP':tp,'FN':fn,'FP':fp,'TN':tn,'positives':tp+fn,'negatives':fp+tn,
            'recall':tp/(tp+fn) if tp+fn else None,'precision':tp/(tp+fp) if tp+fp else None,
            'FPR':fp/(fp+tn) if fp+tn else None}

def threshold_metrics(yval,pval,gval,ytest,ptest,gtest):
    out={}
    for budget in FPR_BUDGETS:
        threshold,allowed=select_threshold(np.asarray(pval)[~np.asarray(yval,bool)],budget)
        out[str(budget)]={'threshold':threshold,'validation_false_positives_allowed':allowed,
            'validation':counts(yval,pval,threshold), 'test':counts(ytest,ptest,threshold),
            'validation_by_group':{str(k):counts(yval[gval==k],pval[gval==k],threshold) for k in np.unique(gval)},
            'test_by_group':{str(k):counts(ytest[gtest==k],ptest[gtest==k],threshold) for k in np.unique(gtest)}}
        assert out[str(budget)]['validation']['FP']<=allowed
    return out

def macro_ap(y,p,groups):
    from sklearn.metrics import average_precision_score
    per={str(k):float(average_precision_score(y[groups==k],p[groups==k])) for k in np.unique(groups)}
    return float(np.mean(list(per.values()))),per

def fit_logistic(z,y,groups,selected_c=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss
    from sklearn.exceptions import ConvergenceWarning
    mu,sd=z['training'].mean(0),z['training'].std(0)
    sd=np.where(sd>1e-10,sd,1)
    zz={k:((a-mu)/sd).astype(np.float32) for k,a in z.items()}
    fits={}; captured=[]
    def one(c):
        with warnings.catch_warnings(record=True) as ww:
            warnings.simplefilter('always',ConvergenceWarning)
            mdl=LogisticRegression(C=c,tol=1e-7,max_iter=5000,solver='lbfgs').fit(zz['training'],y['training'])
        captured.extend({'C':c,'message':str(w.message)} for w in ww)
        pv=mdl.predict_proba(zz['validation'])[:,1]
        loss=float(np.mean([log_loss(y['validation'][groups['validation']==k],pv[groups['validation']==k],labels=[0,1]) for k in np.unique(groups['validation'])]))
        fits[c]=(loss,mdl)
    if selected_c is not None: one(float(selected_c))
    else:
        for c in [.001,.01,.1,1.,10.,100.]: one(c)
        for _ in range(2):
            best=min(fits,key=lambda c:(fits[c][0],c))
            if best==min(fits): one(best/10)
            elif best==max(fits): one(best*10)
            else: break
    best=min(fits,key=lambda c:(fits[c][0],c)); mdl=fits[best][1]
    probabilities={k:mdl.predict_proba(v)[:,1] for k,v in zz.items()}
    info={'C':float(best),'validation_loss':fits[best][0],'iterations':int(mdl.n_iter_[0]),
          'grid':{str(c):q[0] for c,q in fits.items()},'warnings':captured,'reused_selected_C':selected_c is not None}
    saved={'classifier_coef':mdl.coef_.copy(),'classifier_intercept':mdl.intercept_.copy(),
           'standardization_mean':mu,'standardization_sd':sd}
    return probabilities,info,saved

def new_train(x,w0,mu,wts,seed,epochs,tied,device,record=True):
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    dev=torch.device(device)
    a=torch.as_tensor(x.toarray() if hasattr(x,'toarray') else x,device=dev)
    enc=torch.nn.Parameter(torch.as_tensor(w0,dtype=torch.float32,device=dev).clone())
    dec=enc if tied else torch.nn.Parameter(enc.detach().clone())
    b=torch.nn.Parameter(torch.as_tensor(mu-w0.T@(w0@mu),dtype=torch.float32,device=dev))
    assert tied or enc.data_ptr()!=dec.data_ptr()
    wt=torch.as_tensor(wts,dtype=torch.float32,device=dev)
    parameters=[enc,b] if tied else [enc,dec,b]
    opt=torch.optim.Adam(parameters,lr=3e-4)
    torch.manual_seed(seed)
    if dev.type=='cuda': torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        p=(a[:8]@enc.T)@dec+b
        init_difference=float((p-((a[:8]@enc.T)@enc+b)).abs().max())
    assert init_difference==0
    batch_hash=hashlib.sha256(); updates=0; trace=[]; t0=time.monotonic()
    for epoch in range(epochs):
        order=torch.randperm(len(a),device=dev)
        batch_hash.update(order.cpu().numpy().tobytes())
        for bi in order.split(1024):
            opt.zero_grad(set_to_none=True)
            pred=((a[bi]@enc.T)@dec+b).relu()
            loss=(((pred-a[bi])**2).mean(1)*wt[bi]).mean()
            loss.backward();opt.step();updates+=1
        if epoch==0 or (epoch+1)%100==0 or epoch+1==epochs:
            val=float(loss.detach().cpu());assert np.isfinite(val)
            trace.append({'epoch':epoch+1,'last_batch_loss':val})
            if record: print('TRAIN',('tied_replay' if tied else 'untied'),epoch+1,'loss',round(val,6),flush=True)
    if dev.type=='cuda': torch.cuda.synchronize()
    out={'encoder':enc.detach().cpu().numpy().copy(),'decoder':dec.detach().cpu().numpy().copy(),'bias':b.detach().cpu().numpy().copy()}
    assert all(np.isfinite(a).all() for a in out.values())
    info={'seconds':time.monotonic()-t0,'epochs':epochs,'updates':updates,'seed':seed,
          'tied':tied,'initial_prediction_max_difference':init_difference,'batch_order_sha256':batch_hash.hexdigest(),
          'parameter_count':sum(p.numel() for p in parameters),'training_trace':trace}
    del a,enc,dec,b,wt,opt,pred,loss
    if dev.type=='cuda': torch.cuda.empty_cache()
    return out,info

def verify_frozen():
    freeze=HERE/'FREEZE.json'
    if not freeze.exists(): return
    f=json.loads(freeze.read_text())
    for rel,h in f['followup_files'].items(): assert sha(HERE/rel)==h,rel

