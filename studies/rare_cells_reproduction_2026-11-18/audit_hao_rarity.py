"""Independently replay splits, geometry, selected models and held-out metrics."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(k,'4')
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.metrics import average_precision_score,log_loss
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'output/hao';OUT=DATA/'rarity_mechanism'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b,atol=1e-6):np.testing.assert_allclose(a,b,rtol=1e-5,atol=atol)

def predict_mlp(state,a):
    # Independent NumPy implementation of Linear-ReLU-Linear-sigmoid.
    return expit(np.maximum(a@state['0.weight'].numpy().T+state['0.bias'].numpy(),0)
                 @state['2.weight'].numpy().T+state['2.bias'].numpy()).ravel()

def audit(partial=False):
    meta=np.load(DATA/'metadata.npz');ci={c:i for i,c in enumerate(meta['cell_id'])}
    gi={g:i for i,g in enumerate(meta['gene_id'])};x=sparse.load_npz(DATA/'log_tcells.npz')
    records=[];units=0;replays=0;late=0;boundaries=0;maxdiff=0.;trial_count=0
    for fold in range(4):
        path=OUT/f'fold{fold}'
        if partial and not (path/'LOCK.json').exists():continue
        lock=load(path/'LOCK.json')
        for name,h in lock['hashes'].items():assert sha(ROOT/name)==h,name
        base=DATA/f'readouts_fold{fold}/split_seed0.npz';assert sha(base)==lock['split_hash']
        bs=np.load(base);split=np.load(path/'split.npz')
        assert set(split['training_cells'])==set(bs['representation_cells'])|set(bs['classifier_cells'])
        for k in ['validation_cells','test_cells','genes']:np.testing.assert_array_equal(split[k],bs[k])
        train,val,test=[np.array([ci[c] for c in split[k]]) for k in ['training_cells','validation_cells','test_cells']]
        for a,b in [(train,val),(train,test),(val,test)]:assert not set(meta['donor'][a])&set(meta['donor'][b])
        genes=np.array([gi[g] for g in split['genes']]);raw=x[test][:,genes].toarray();valid=x[val][:,genes].toarray()
        allresults=load(path/('RESULTS.json' if (path/'RESULTS.json').exists() else 'PROGRESS.json'))
        if not partial:assert len(allresults)==48
        for seed in range(3):
            if partial and not all((path/f'sample_{seed}_{c}.npz').exists() for c in ['high','low','weighted']):continue
            sam={c:np.load(path/f'sample_{seed}_{c}.npz') for c in ['high','low','weighted']}
            np.testing.assert_array_equal(sam['low']['cell_id'],sam['weighted']['cell_id'])
            sets={};highmean=None
            for cond,s in sam.items():
                ids=np.array([ci[c] for c in s['cell_id']]);assert len(set(ids))==10000
                assert set(s['cell_id'])<=set(bs['representation_cells'])
                targets=set(ids[meta['celltype.l2'][ids]=='gdT']);other=set(ids)-targets;sets[cond]=(targets,other)
                assert len(targets)==(500 if cond=='high' else 50)
                close(s['weights'].mean(),1)
                share=s['weights'][meta['celltype.l2'][ids]=='gdT'].sum()/s['weights'].sum()
                close(share,.005 if cond=='low' else .05)
                if cond=='high':highmean=np.asarray(x[ids][:,genes].mean(0)).ravel()
            assert sets['low'][0]<=sets['high'][0] and sets['high'][1]<=sets['low'][1]
            init_hashes=[]
            for architecture in (['relu','linear'] if seed==0 else ['relu']):
                for cond in ['high','low','weighted']:
                    unit=path/f'{architecture}_{seed}_{cond}'
                    if partial and not (unit/'DONE.json').exists():continue
                    assert load(unit/'DONE.json')['status']=='complete'
                    assert load(unit/'DONE.json')['selected_hash']==sha(unit/'selected.pt')
                    selection=load(unit/'selection.json');j=selection['best'];trials=selection['trials']
                    assert j==min(range(len(trials)),key=lambda i:(trials[i]['validation_mse'],trials[i]['rate']))
                    for trial in trials:
                        best=min(trial['curve'],key=lambda r:r['validation_mse'])
                        close(best['validation_mse'],trial['validation_mse'],atol=2e-8)
                        init_hashes.append(trial['initialization_hash'])
                    late+=int(trials[j]['late_checkpoint']);boundaries+=int(selection['boundary']);trial_count+=len(trials)
                    state=torch.load(unit/'selected.pt',map_location='cpu',weights_only=True)
                    w=state['W'].numpy();b=state['b'].numpy();geo=np.load(unit/'geometry.npz')
                    relu=architecture=='relu'
                    vp=valid@w.T;per=[]
                    for start in range(0,len(valid),512):
                        pred=vp[start:start+512]@w+b
                        if relu:pred=np.maximum(pred,0)
                        per.extend(((pred-valid[start:start+512])**2).mean(1))
                    valm=np.mean([np.asarray(per)[meta['donor'][val]==d].mean() for d in np.unique(meta['donor'][val])])
                    close(valm,trials[j]['validation_mse'],atol=2e-6)
                    # Independent leverage computation using the Gram pseudoinverse.
                    wd=w.astype(float);pinv=np.linalg.pinv(wd@wd.T,rcond=1e-12)
                    lev=np.sum(wd*(pinv@wd),axis=0);close(lev,geo['leverage'],atol=1e-8)
                    assert np.isclose(lev.sum(),geo['rank'])
                    saved=np.load(unit/'marker_predictions.npz');np.testing.assert_array_equal(saved['cell_id'],split['test_cells'])
                    symbols=meta['gene_symbol'][genes];mi=np.array([np.flatnonzero(symbols==s)[0] for s in saved['markers']])
                    actual=raw[:,mi];norm2=np.sum(wd[:,mi]**2,axis=0)
                    pre=(raw@wd.T)@wd[:,mi]+b[mi];own=actual*norm2
                    close(pre,saved['preactivation'],atol=2e-6);close(actual,saved['actual']);close(own,saved['own'])
                    transform=(lambda a:np.maximum(a,0)) if relu else (lambda a:a)
                    close(transform(pre),saved['prediction']);close(transform(pre-own),saved['no_own'])
                    close(transform(own+b[mi]),saved['own_only']);close(highmean[mi],saved['mean'])
                    for jj,g in enumerate(mi):
                        d=norm2[jj]**2/np.sum((wd.T@wd[:,g])**2) if norm2[jj]>0 else 0.
                        close(d,geo['D'][g],atol=1e-10)
                    for row in load(unit/'marker_metrics.json'):
                        jj=int(np.flatnonzero(saved['markers']==row['symbol'])[0])
                        mask=(meta['donor'][test]==row['donor'])&((meta['celltype.l2'][test]==row['target']) if row['group']=='target' else (meta['celltype.l2'][test]!=row['target']))
                        assert mask.sum()==row['n']
                        for key,pred in [('mse',saved['prediction']),('no_own_mse',saved['no_own']),('own_only_mse',saved['own_only'])]:
                            close(np.mean((pred[mask,jj]-actual[mask,jj])**2),row[key])
                    scale=np.load(unit/'scale.npz');z=raw@w.T
                    z=np.asarray((z[:,scale['variable']]-scale['mean'])/scale['scale'],dtype=np.float32)
                    zval=np.asarray((vp[:,scale['variable']]-scale['mean'])/scale['scale'],dtype=np.float32)
                    ztrain=np.asarray(x[train][:,genes]@w.T)
                    close(ztrain[:,scale['variable']].mean(0,dtype=np.float64),scale['mean'],atol=2e-4)
                    close(ztrain[:,scale['variable']].std(0,dtype=np.float64),scale['scale'],atol=2e-4)
                    for target in ['gdT','MAIT']:
                        for family in ['logistic','MLP']:
                            pred=np.load(unit/f'predictions_{target}_{family}.npz')
                            np.testing.assert_array_equal(pred['cell_id'],split['test_cells'])
                            y=(meta['celltype.l2'][test]==target).astype(int);np.testing.assert_array_equal(y,pred['y'])
                            if family=='logistic':
                                m=np.load(unit/f'model_{target}_{family}.npz');p=expit(z@m['coef']+m['intercept'])
                                pv=expit(zval@m['coef']+m['intercept'])
                            else:
                                m=torch.load(unit/f'model_{target}_{family}.pt',map_location='cpu',weights_only=True);p=predict_mlp(m,z)
                                pv=predict_mlp(m,zval)
                            maxdiff=max(maxdiff,float(np.max(np.abs(p-pred['p']))));close(p,pred['p'],atol=2e-5)
                            row=next(r for r in allresults if r['unit']==unit.name and r['target']==target and r['family']==family)
                            for d,metrics in row['test'].items():
                                mask=meta['donor'][test]==d
                                close(average_precision_score(y[mask],pred['p'][mask]),metrics['AP'],atol=1e-12)
                                close(log_loss(y[mask],pred['p'][mask],labels=[0,1]),metrics['log_loss'],atol=1e-12)
                            sel=load(unit/f'selection_{target}_{family}.json')
                            yv=(meta['celltype.l2'][val]==target).astype(int)
                            valrisk=np.mean([log_loss(yv[meta['donor'][val]==d],pv[meta['donor'][val]==d],labels=[0,1]) for d in np.unique(meta['donor'][val])])
                            close(valrisk,sel['validation_loss'],atol=2e-5)
                            vv=[t['validation_loss'] for t in sel['trials'] if t.get('converged',True)]
                            close(sel['validation_loss'],min(vv),atol=1e-10);boundaries+=int(sel['boundary_after_extension'])
                            replays+=1
                    units+=1
                    print('AUDITED',fold,seed,cond,architecture,flush=True)
            assert len(set(init_hashes))<=1,'Paired initializations changed'
        records.append({'fold':fold,'test_donors':np.unique(meta['donor'][test]).tolist()})
    if not partial:assert units==48 and replays==192
    result={'status':'partial_passed' if partial else 'passed','units':units,'prediction_replays':replays,'candidate_AE_fits':trial_count,
        'late_AE_checkpoints':late,'boundary_selections_AE_and_readouts':boundaries,
        'max_probability_replay_difference':maxdiff,'folds':records,
        'checks':['source hashes','donor exclusion','counts and nested draws','exact loss shares',
          'paired initialization','validation selection','independent geometry and component algebra',
          'saved model prediction replay','per-donor metric recalculation']}
    (OUT/('PARTIAL_AUDIT.json' if partial else 'AUDIT.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');p.add_argument('--partial',action='store_true');args=p.parse_args()
    if args.wait:
        deadline=time.monotonic()+12*3600
        while not all((OUT/f'fold{i}/RESULTS.json').exists() for i in range(4)):
            if time.monotonic()>deadline:raise TimeoutError('Rarity results not complete within 12 hours')
            time.sleep(30)
    torch.set_num_threads(4)
    with threadpool_limits(4):audit(args.partial)
