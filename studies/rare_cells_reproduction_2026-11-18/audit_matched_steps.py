"""Verify matched optimization paths and summarize the fixed-step sensitivity."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'4')
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import argparse
import hashlib
import json
import time
import numpy as np
from scipy import sparse
from scipy.stats import t
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'output/hao';OUT=DATA/'matched_steps';BASE=DATA/'rarity_mechanism'
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def interval(a,seed=False):
    a=np.asarray(a,float)
    if seed:
        margin=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a));ci=[a.mean()-margin,a.mean()+margin]
    else:
        ix=np.random.default_rng(18).integers(0,len(a),(5000,len(a)));ci=np.quantile(a[ix].mean(1),[.025,.975])
    return {'mean':float(a.mean()),'ci95':np.asarray(ci).tolist(),'values':a.tolist()}
def main():
    with np.load(DATA/'metadata.npz') as z:meta={k:z[k] for k in z.files}
    ci={c:i for i,c in enumerate(meta['cell_id'])};gi={g:i for i,g in enumerate(meta['gene_id'])}
    x=sparse.load_npz(DATA/'log_tcells.npz');geo_values={};mse_values={};units=0;checks=0
    for fold in range(4):
        base=OUT/f'fold{fold}';lock=load(base/'LOCK.json')
        for p,h in lock['hashes'].items():assert sha(ROOT/p)==h
        assert len(load(base/'RESULTS.json'))==6
        split=np.load(BASE/f'fold{fold}/split.npz');genes=np.array([gi[g] for g in split['genes']]);test=np.array([ci[c] for c in split['test_cells']])
        for seed in range(3):
            pair=[load(base/f'{seed}_{cond}/DONE.json') for cond in ['low','weighted']]
            for k in ['rate','initialization_hash','permutation_hash']:assert pair[0][k]==pair[1][k],k
            assert [h['rate'] for h in pair[0]['history']]==[h['rate'] for h in pair[1]['history']]
            assert [h['epoch'] for h in pair[0]['history']]==list(range(100,801,100))
            for cond,receipt in zip(['low','weighted'],pair):
                unit=base/f'{seed}_{cond}';assert sha(BASE/f'fold{fold}/sample_{seed}_{cond}.npz')==receipt['sample_hash']
                for epoch in [100,400,800]:
                    state=torch.load(unit/f'epoch{epoch}.pt',map_location='cpu',weights_only=True)
                    w=state['W'].numpy().astype(float);b=state['b'].numpy().astype(float);g=np.load(unit/f'geometry{epoch}.npz');p=np.load(unit/f'markers{epoch}.npz')
                    mi=np.array([np.flatnonzero(meta['gene_symbol'][genes]==s)[0] for s in p['markers']])
                    norm2=np.sum(w[:,mi]**2,axis=0);gram=w.T@w[:,mi]
                    np.testing.assert_allclose(norm2**2/np.sum(gram**2,axis=0),g['D'][mi],atol=1e-12)
                    np.testing.assert_allclose(np.sum(g['leverage']),g['rank'],atol=1e-9)
                    sub=np.linspace(0,len(test)-1,32,dtype=int);actual=x[test[sub]][:,genes].toarray()
                    pre=(actual@w.T)@w[:,mi]+b[mi];own=actual[:,mi]*norm2
                    np.testing.assert_allclose(np.maximum(pre,0),p['prediction'][sub],rtol=1e-6,atol=2e-6)
                    np.testing.assert_allclose(np.maximum(pre-own,0),p['no_own'][sub],rtol=1e-6,atol=2e-6)
                    np.testing.assert_allclose(np.maximum(own+b[mi],0),p['own_only'][sub],rtol=1e-6,atol=2e-6)
                    rows=load(unit/f'metrics{epoch}.json')
                    for target in ['gdT','MAIT']:
                        syms=sorted(set(r['symbol'] for r in rows if r['target']==target))
                        for name in ['D','leverage','norm']:
                            geo_values[fold,seed,cond,epoch,target,name]=float(np.mean([next(r[name] for r in rows if r['symbol']==s) for s in syms]))
                        for donor in np.unique(meta['donor'][test]):
                            selected=[r for r in rows if r['target']==target and r['donor']==donor and r['group']=='target']
                            for r in selected:
                                j=int(np.flatnonzero(p['markers']==r['symbol'])[0]);mask=(meta['donor'][test]==donor)&(meta['celltype.l2'][test]==target)
                                np.testing.assert_allclose(np.mean((p['prediction'][mask,j]-p['actual'][mask,j])**2),r['mse'],atol=1e-12)
                            mse_values[donor,seed,cond,epoch,target]=float(np.mean([r['mse'] for r in selected]))
                    checks+=1
                units+=1;print('MATCHED_AUDITED',fold,seed,cond,flush=True)
    contrasts=[];levels=[]
    for target in ['gdT','MAIT']:
        for epoch in [100,400,800]:
            for metric in ['D','leverage','norm']:
                delta=[np.mean([geo_values[f,s,'weighted',epoch,target,metric]-geo_values[f,s,'low',epoch,target,metric] for f in range(4)]) for s in range(3)]
                contrasts.append({'target':target,'epoch':epoch,'metric':metric,'contrast':'weighted-low','uncertainty':'seed t interval conditional on fitting folds',**interval(delta,True)})
                for cond in ['low','weighted']:
                    levels.append({'target':target,'epoch':epoch,'metric':metric,'condition':cond,
                        'mean':float(np.mean([geo_values[f,s,cond,epoch,target,metric] for f in range(4) for s in range(3)]))})
            delta=[np.mean([mse_values[d,s,'weighted',epoch,target]-mse_values[d,s,'low',epoch,target] for s in range(3)]) for d in [f'P{i}' for i in range(1,9)]]
            contrasts.append({'target':target,'epoch':epoch,'metric':'target_marker_mse','contrast':'weighted-low',
                              'uncertainty':'donor bootstrap after averaging seeds',**interval(delta)})
    summary={'status':'passed','fits':units,'checkpoints':checks,'contrasts':contrasts,'levels':levels,
        'primary_epoch':800,'scope':'Matched sample, initialization, permutation and LR history. Geometry and marker reconstruction, no new classifier fits.'}
    (OUT/'SUMMARY.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n');print('MATCHED_AUDIT_COMPLETE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    if args.wait:
        deadline=time.monotonic()+12*3600
        while not all((OUT/f'fold{f}/RESULTS.json').exists() for f in range(4)):
            if time.monotonic()>deadline:raise TimeoutError('Matched controls incomplete')
            time.sleep(20)
    torch.set_num_threads(4)
    with threadpool_limits(4):main()
