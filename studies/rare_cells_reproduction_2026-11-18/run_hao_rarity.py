"""Paired rarity/weight intervention with validation selection and saved mechanisms."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(k,'4')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from scipy.special import expit
from scipy.sparse.linalg import svds
from sklearn.preprocessing import StandardScaler
import torch
from threadpoolctl import threadpool_limits
from benchmark_hao_ae import TiedAE
from run_hao_readouts import save,digest,fit_nn,predict_nn,test_scores
from run_hao_final_controls import linear
from audit_hao_markers import PANELS

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'
OUT=DATA/'rarity_mechanism'
N=10000
WIDTH=50
CONDITIONS=['high','low','weighted']

def quotas(capacity,n):
    capacity=np.asarray(capacity,int)
    assert 0<=n<=capacity.sum()
    ideal=capacity*n/capacity.sum(); q=np.floor(ideal).astype(int)
    for j in np.argsort(-(ideal-q),kind='stable')[:n-int(q.sum())]:q[j]+=1
    assert q.sum()==n and np.all(q<=capacity)
    return q

def nested_draw(rows,strata,large,small,rng):
    keys,counts=np.unique(strata[rows],return_counts=True)
    q=quotas(counts,large);s=quotas(q,small)
    big=[];little=[]
    for key,nn,kk in zip(keys,q,s):
        selected=rng.permutation(rows[strata[rows]==key])[:nn]
        big.extend(selected);little.extend(selected[:kk])
    return np.asarray(big,int),np.asarray(little,int)

def make_samples(rep,labels,donors,seed):
    rng=np.random.default_rng(17000+seed)
    target=rep[labels[rep]=='gdT'];other=rep[labels[rep]!='gdT']
    hi,lo=nested_draw(target,donors,500,50,rng)
    strata=np.char.add(np.char.add(donors.astype(str),'|'),labels.astype(str))
    olo,ohi=nested_draw(other,strata,9950,9500,rng)
    high=np.sort(np.r_[hi,ohi]);low=np.sort(np.r_[lo,olo])
    assert len(high)==len(low)==N and len(set(high))==len(set(low))==N
    return {'high':high,'low':low,'weighted':low.copy()}

def weights(labels,condition):
    w=np.ones(len(labels),dtype=np.float32)
    if condition=='weighted':
        p=float(np.mean(labels=='gdT'));w[labels=='gdT']=.05*(1-p)/(p*.95)
        w/=w.mean()
        assert np.isclose(w[labels=='gdT'].sum()/w.sum(),.05,atol=1e-7)
    return w

def geometry(w):
    w=np.asarray(w,np.float64);norm2=np.sum(w*w,axis=0)
    denom=np.sum(w*((w@w.T)@w),axis=0)
    d=np.divide(norm2**2,denom,out=np.zeros_like(norm2),where=denom>0)
    _,s,v=np.linalg.svd(w,full_matrices=False)
    rank=int((s>max(w.shape)*np.finfo(float).eps*s[0]).sum())
    lev=np.sum(v[:rank]**2,axis=0)
    assert np.isclose(lev.sum(),rank) and np.all(d>=-1e-10) and np.all(d<=1+1e-8)
    return {'D':d,'leverage':lev,'norm':np.sqrt(norm2),'singular_values':s,'rank':rank}

@torch.no_grad()
def validation(model,v,vd,relu):
    per=[]
    for b in v.split(2048):
        pred=(b@model.W.T)@model.W+model.b
        if relu:pred=pred.relu()
        per.append(((pred-b)**2).mean(1).cpu().numpy())
    loss=np.concatenate(per)
    return float(np.mean([loss[vd==d].mean() for d in np.unique(vd)]))

def fit_ae(a,w,v,vd,rate,seed,relu):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=TiedAE(a.shape[1],WIDTH).cuda()
    init=digest_state(model.state_dict())
    opt=torch.optim.Adam(model.parameters(),lr=rate)
    sch=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=5,threshold=1e-4,min_lr=1e-5)
    best=np.inf;best_epoch=0;state=None;curve=[];cap=400;start=time.monotonic()
    for epoch in range(1,801):
        perm=torch.randperm(len(a),device='cuda');total=0.
        for idx in perm.split(1024):
            opt.zero_grad(set_to_none=True)
            pred=(a[idx]@model.W.T)@model.W+model.b
            if relu:pred=pred.relu()
            loss=(((pred-a[idx])**2).mean(1)*w[idx]).mean()
            assert torch.isfinite(loss)
            loss.backward()
            grad=float(torch.sqrt(sum((p.grad**2).sum() for p in model.parameters())).item())
            opt.step();total+=float(loss.item())*len(idx)
        sch.step(total/len(a))
        if epoch%10==0 or epoch==1:
            val=validation(model,v,vd,relu)
            curve.append({'epoch':epoch,'training_objective':total/len(a),'validation_mse':val,
                          'last_batch_grad':grad,'lr':opt.param_groups[0]['lr']})
            if val<best-1e-8:
                best=val;best_epoch=epoch;state={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
            if epoch>=100 and epoch-best_epoch>=60:break
        if epoch==400:
            if best_epoch>=360:
                cap=800
                for group in opt.param_groups:group['lr']=max(1e-5,group['lr']/2)
            else:break
    final={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
    return state,final,{'rate':rate,'validation_mse':best,'selected_epoch':best_epoch,
        'epochs':epoch,'cap':cap,'late_checkpoint':epoch==cap and best_epoch>=cap-40,
        'initialization_hash':init,'seconds':time.monotonic()-start,'curve':curve}

def digest_state(state):
    import hashlib
    h=hashlib.sha256()
    for k in sorted(state):h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()

def load_fold(fold):
    meta=np.load(DATA/'metadata.npz');ci={c:i for i,c in enumerate(meta['cell_id'])}
    gi={g:i for i,g in enumerate(meta['gene_id'])}
    split=np.load(DATA/f'readouts_fold{fold}/split_seed0.npz')
    ix={k:np.array([ci[c] for c in split[k]]) for k in
        ['representation_cells','classifier_cells','validation_cells','test_cells']}
    genes=np.array([gi[g] for g in split['genes']])
    return meta,ix,genes

def preflight():
    OUT.mkdir(exist_ok=True)
    records=[]
    for fold in range(4):
        meta,ix,genes=load_fold(fold);labels=meta['celltype.l2'];rep=ix['representation_cells']
        for seed in range(3):
            sm=make_samples(rep,labels,meta['donor'],seed)
            records.append({'fold':fold,'seed':seed,'eligible':len(rep),
                'eligible_target':int((labels[rep]=='gdT').sum()),'genes':len(genes),
                'high_target':int((labels[sm['high']]=='gdT').sum()),
                'low_target':int((labels[sm['low']]=='gdT').sum()),
                'weighted_target_share':float(weights(labels[sm['low']],'weighted')[labels[sm['low']]=='gdT'].sum()/N)})
            assert not set(sm['high']) & set(ix['classifier_cells'])
            assert not set(sm['low']) & set(np.r_[ix['validation_cells'],ix['test_cells']])
            for panel in PANELS.values():
                for sym in panel:assert np.sum(meta['gene_symbol'][genes]==sym)==1
    save(OUT/'PREFLIGHT.json',{'status':'passed','rows':records})
    print('PREFLIGHT_PASSED',len(records),flush=True)

def diagnostics(w,b,x,idx,genes,meta,mu,relu):
    w=np.asarray(w,np.float64);b=np.asarray(b,np.float64);geo=geometry(w)
    symbols=meta['gene_symbol'][genes]
    markers=[int(np.flatnonzero(symbols==s)[0]) for p in PANELS.values() for s in p]
    wm=w[:,markers];norm2=np.sum(wm**2,axis=0)
    actual=x[:,markers].astype(float)
    pre=np.empty_like(actual)
    for i in range(0,len(x),1024):pre[i:i+1024]=(x[i:i+1024]@w.T)@wm+b[markers]
    own=actual*norm2
    transform=(lambda a:np.maximum(a,0)) if relu else (lambda a:a)
    pred=transform(pre);no_own=transform(pre-own);own_only=transform(own+b[markers])
    rows=[]
    for j,m in enumerate(markers):
        target='MAIT' if j<3 else 'gdT'
        for donor in np.unique(meta['donor'][idx]):
            for group in ['target','other']:
                mask=(meta['donor'][idx]==donor)&((meta['celltype.l2'][idx]==target) if group=='target' else (meta['celltype.l2'][idx]!=target))
                assert mask.any()
                mse=lambda p:float(np.mean((p[mask]-actual[mask,j])**2))
                rows.append({'symbol':str(symbols[m]),'target':target,'donor':str(donor),'group':group,
                    'n':int(mask.sum()),'mse':mse(pred[:,j]),'no_own_mse':mse(no_own[:,j]),
                    'own_only_mse':mse(own_only[:,j]),'mean_mse':mse(np.full(len(x),mu[m])),
                    'D':float(geo['D'][m]),'leverage':float(geo['leverage'][m]),'norm':float(geo['norm'][m])})
    return geo,rows,{'cell_id':meta['cell_id'][idx],'markers':symbols[markers],
        'actual':actual,'preactivation':pre,'own':own,'bias':b[markers],
        'prediction':pred,'no_own':no_own,'own_only':own_only,'mean':mu[markers]}

def pca_reference(a,weights_,out):
    w=weights_.astype(np.float64);mu=np.average(a,axis=0,weights=w)
    centered=(a.astype(np.float64)-mu)*np.sqrt(w[:,None]/w.sum())
    _,s,vt=svds(centered,k=WIDTH,solver='arpack',tol=1e-7,random_state=0)
    order=np.argsort(-s);s=s[order];vt=vt[order]
    residual=np.linalg.norm(centered.T@(centered@vt.T)-vt.T*s**2,axis=0)/np.maximum(s*s,1e-12)
    assert residual.max()<1e-4
    mse=(np.sum(centered**2)-np.sum(s*s))/a.shape[1]
    np.savez_compressed(out/'pca_reference.npz',mean=mu,components=vt,singular_values=s,
                        relative_eigen_residual=residual,training_mse=mse)
    return float(mse)

def run(fold):
    assert json.loads((OUT/'PREFLIGHT.json').read_text())['status']=='passed'
    out=OUT/f'fold{fold}';out.mkdir(exist_ok=False)
    dependencies=[Path(__file__),ROOT/'RARITY_MECHANISM_PROTOCOL.md',ROOT/'run_hao_readouts.py',
                  ROOT/'run_hao_final_controls.py',ROOT/'gpu_logistic.py',ROOT/'benchmark_hao_ae.py']
    save(out/'LOCK.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'hashes':{p.name:digest(p) for p in dependencies},'gpu':torch.cuda.get_device_name(0),
        'split_hash':digest(DATA/f'readouts_fold{fold}/split_seed0.npz')})
    meta,ix,genes=load_fold(fold);labels=meta['celltype.l2'];donors=meta['donor']
    x=sparse.load_npz(DATA/'log_tcells.npz')[:,genes]
    rep=ix['representation_cells'];train=np.sort(np.r_[rep,ix['classifier_cells']])
    val=ix['validation_cells'];test=ix['test_cells']
    raw=[x[r].toarray() for r in [train,val,test]]
    vv=torch.as_tensor(raw[1],device='cuda')
    np.savez_compressed(out/'split.npz',training_cells=meta['cell_id'][train],
        validation_cells=meta['cell_id'][val],test_cells=meta['cell_id'][test],genes=meta['gene_id'][genes])
    selected_rates={};results=[]
    for seed in range(3):
        samples=make_samples(rep,labels,donors,seed)
        mu=np.asarray(x[samples['high']].mean(0)).ravel()
        for cond in CONDITIONS:
            a=x[samples[cond]].toarray();w=weights(labels[samples[cond]],cond)
            np.savez_compressed(out/f'sample_{seed}_{cond}.npz',cell_id=meta['cell_id'][samples[cond]],weights=w)
            aa=torch.as_tensor(a,device='cuda');wt=torch.as_tensor(w,device='cuda')
            for architecture in (['relu','linear'] if seed==0 else ['relu']):
                unit=out/f'{architecture}_{seed}_{cond}';unit.mkdir()
                rates=[.0003,.001,.003] if seed==0 else [selected_rates[architecture,cond]]
                trials=[];states=[];finals=[]
                def candidate(rate):
                    state,final,info=fit_ae(aa,wt,vv,donors[val],rate,seed,architecture=='relu')
                    trials.append(info);states.append(state);finals.append(final)
                    print('RARITY_AE',fold,seed,cond,architecture,rate,info['selected_epoch'],round(info['seconds'],1),flush=True)
                for rate in rates:candidate(rate)
                best=min(range(len(trials)),key=lambda j:(trials[j]['validation_mse'],trials[j]['rate']))
                if seed==0 and trials[best]['rate'] in [min(rates),max(rates)]:
                    rate=min(rates)/3 if trials[best]['rate']==min(rates) else max(rates)*3
                    rates.append(rate);candidate(rate)
                    best=min(range(len(trials)),key=lambda j:(trials[j]['validation_mse'],trials[j]['rate']))
                selected_rates[architecture,cond]=trials[best]['rate']
                state=states[best];torch.save(state,unit/'selected.pt');torch.save(finals[best],unit/'final.pt')
                save(unit/'selection.json',{'best':best,'trials':trials,
                    'boundary':trials[best]['rate'] in [min(rates),max(rates)]})
                ww=state['W'].numpy();bb=state['b'].numpy()
                geo,diags,preds=diagnostics(ww,bb,raw[2],test,genes,meta,mu,architecture=='relu')
                np.savez_compressed(unit/'geometry.npz',gene_id=meta['gene_id'][genes],gene_symbol=meta['gene_symbol'][genes],**geo,
                    training_mean=a.mean(0),training_variance=a.var(0))
                marker_ix=np.array([np.flatnonzero(meta['gene_symbol'][genes]==s)[0] for panel in PANELS.values() for s in panel])
                columns=ww[:,marker_ix].astype(float);norm=np.linalg.norm(columns,axis=0)
                cos=np.divide(columns.T@columns,norm[:,None]*norm[None,:],out=np.zeros((6,6)),where=(norm[:,None]*norm[None,:])>0)
                np.savez_compressed(unit/'marker_relationships.npz',symbols=meta['gene_symbol'][genes][marker_ix],
                    cosine=cos,training_correlation=np.corrcoef(a[:,marker_ix].astype(float),rowvar=False))
                np.savez_compressed(unit/'marker_predictions.npz',**preds);save(unit/'marker_metrics.json',diags)
                with torch.no_grad():
                    loss=[]
                    for start in range(0,len(a),2048):
                        batch=aa[start:start+2048];p=(batch@state['W'].cuda().T)@state['W'].cuda()+state['b'].cuda()
                        if architecture=='relu':p=p.relu()
                        loss.extend(((p-batch)**2).mean(1).cpu().numpy())
                objective=float(np.average(loss,weights=w))
                ref=pca_reference(a,w,unit) if architecture=='linear' else None
                save(unit/'optimization.json',{'selected_training_objective':objective,'linear_pca_reference':ref,
                    'linear_excess':None if ref is None else objective-ref})
                z=[v@ww.T for v in raw];variable=z[0].var(0)>0;scaler=StandardScaler().fit(z[0][:,variable])
                pp,vp,tp=[np.ascontiguousarray(scaler.transform(v[:,variable]),dtype=np.float32) for v in z]
                np.savez_compressed(unit/'scale.npz',variable=variable,mean=scaler.mean_,scale=scaler.scale_)
                for target in ['gdT','MAIT']:
                    y=(labels[train]==target).astype(int);yv=(labels[val]==target).astype(int)
                    for family in ['logistic','MLP']:
                        if family=='logistic':
                            coef,intercept,info=linear(pp,y,vp,yv,donors[val]);p=expit(tp@coef+intercept)
                            np.savez_compressed(unit/f'model_{target}_{family}.npz',coef=coef,intercept=intercept)
                        else:
                            model,info=fit_nn(pp,y,np.ones(len(pp),np.float32),vp,yv,donors[val],seed)
                            p=predict_nn(model,tp);torch.save(model.state_dict(),unit/f'model_{target}_{family}.pt');del model
                        save(unit/f'selection_{target}_{family}.json',info)
                        yt=(labels[test]==target).astype(int)
                        np.savez_compressed(unit/f'predictions_{target}_{family}.npz',cell_id=meta['cell_id'][test],donor=donors[test],y=yt,p=p)
                        results.append({'fold':fold,'seed':seed,'condition':cond,'architecture':architecture,
                            'target':target,'family':family,'unit':unit.name,'test':test_scores(yt,p,donors[test])})
                        save(out/'PROGRESS.json',results)
                save(unit/'DONE.json',{'status':'complete','selected_hash':digest(unit/'selected.pt')})
                print('RARITY_UNIT_COMPLETE',fold,seed,cond,architecture,flush=True)
                del states,finals,z,pp,vp,tp
            del aa,wt,a
    save(out/'RESULTS.json',results);print('RARITY_FOLD_COMPLETE',fold,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--folds',type=int,nargs='+')
    args=p.parse_args();torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    with threadpool_limits(4):
        if args.preflight:preflight()
        else:
            for fold in args.folds:run(fold)
