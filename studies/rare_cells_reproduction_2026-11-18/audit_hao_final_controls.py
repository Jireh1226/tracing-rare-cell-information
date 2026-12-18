"""Independent final control replay, selection audit, and donor-paired summaries."""
from pathlib import Path
import json
import sys
import time
import numpy as np
from scipy import sparse
from scipy.special import expit
import torch
from torch import nn
from audit_hao_readouts import ap,nll,digest

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'

def main():
    assert json.loads((DATA/'LABEL_SUPPLY_AUDIT.json').read_text())['status']=='passed'
    meta=np.load(DATA/'metadata.npz');x=sparse.load_npz(DATA/'log_tcells.npz')
    ci={c:i for i,c in enumerate(meta['cell_id'])};gi={g:i for i,g in enumerate(meta['gene_id'])}
    values={};counts={'readouts':0,'replays':0,'warm_models':0,'boundary_selections':0,'late_warm_checkpoints':0};reconstruction=[]
    for fold in range(4):
        out=DATA/f'final_controls_fold{fold}'
        lock=json.loads((out/'LOCK.json').read_text())
        for name,h in lock['hashes'].items():assert digest(ROOT/name)==h
        results=json.loads((out/'RESULTS.json').read_text());assert len(results)==18
        split=np.load(DATA/f'readouts_fold{fold}/split_seed0.npz')
        for width in [20,50]:
            sel=json.loads((out/f'warm_selection_AE{width}.json').read_text())
            assert abs(sel['validation_mse']-min(r['validation_mse'] for r in sel['curve']))<1e-7
            counts['warm_models']+=1;counts['late_warm_checkpoints']+=int(sel['late_checkpoint_at_cap'])
            old=json.loads((DATA/f'ae_fold{fold}/selection_ae_seed0_width{width}.json').read_text())
            original=old['trials'][old['selected_trial']]['validation_mse']
            reconstruction.append({'fold':fold,'width':width,'original_validation_mse':original,
                'warm_validation_mse':sel['validation_mse'],'pca_initial_validation_mse':sel['curve'][0]['validation_mse'],
                'selected_epoch':sel['selected_epoch']})
        for r in results:
            rep,target,family=r['representation'],r['target'],r['family'];stem=f'{rep}_{target}_{family}'
            p=np.load(out/f'predictions_{stem}.npz')
            assert np.array_equal(p['cell_id'],split['test_cells'])
            ix=np.array([ci[c] for c in p['cell_id']]);cols=np.array([gi[g] for g in split['genes']])
            assert np.array_equal(p['y'],(meta['celltype.l2'][ix]==target).astype(int))
            assert np.isfinite(p['p']).all() and ((p['p']>=0)&(p['p']<=1)).all()
            for d,v in r['test'].items():
                k=p['donor']==d
                assert abs(ap(p['y'][k],p['p'][k])-v['AP'])<1e-10
                assert abs(nll(p['y'][k],p['p'][k])-v['log_loss'])<1e-6
                for metric in ['AP','log_loss']:values[rep,family,target,metric,d]=v[metric]
            xx=x[ix[:64]][:,cols].toarray()
            if rep.startswith('PCA'):
                pc=np.load(DATA/f'pca_refined_fold{fold}/pca_seed0.npz');w=pc['components'][:int(rep[3:])]
                xx=xx@w.T-pc['mean']@w.T
            elif 'AE' in rep:
                width=int(rep.split('AE')[1])
                path=out/f'warm_AE{width}.pt' if rep.startswith('warm') else DATA/f'ae_fold{fold}/ae_seed0_width{width}.pt'
                w=torch.load(path,map_location='cpu',weights_only=True)['W'].numpy();xx=xx@w.T
            scale=np.load(out/f'scale_{rep}.npz');xx=xx[:,scale['variable']];xx-=scale['mean'];xx/=scale['scale']
            if family=='logistic':
                m=np.load(out/f'model_{stem}.npz');replay=expit(xx@m['coef']+m['intercept'])
            else:
                m=nn.Sequential(nn.Linear(xx.shape[1],64),nn.ReLU(),nn.Linear(64,1))
                m.load_state_dict(torch.load(out/f'model_{stem}.pt',map_location='cpu',weights_only=True))
                with torch.no_grad():replay=torch.sigmoid(m(torch.from_numpy(np.ascontiguousarray(xx)))).numpy().ravel()
            error=float(np.max(np.abs(replay-p['p'][:64])))
            assert error<2e-4,(stem,error)
            sel=json.loads((out/f'selection_{stem}.json').read_text())
            valid=[t for t in sel['trials'] if t.get('converged',True)]
            assert abs(sel['validation_loss']-min(t['validation_loss'] for t in valid))<1e-12
            counts['boundary_selections']+=int(sel['boundary_after_extension'])
            counts['readouts']+=1;counts['replays']+=1
        for r in json.loads((DATA/f'full_labels_fold{fold}/RESULTS.json').read_text()):
            for d,v in r['test'].items():
                for metric in ['AP','log_loss']:values[r['representation'],'logistic',r['target'],metric,d]=v[metric]
    donors=sorted(set(meta['donor']));rng=np.random.default_rng(20261118);boots=rng.integers(0,8,size=(5000,8))
    means=[];contrasts=[]
    def vector(rep,family,target,metric):return np.array([values[rep,family,target,metric,d] for d in donors])
    def add(label,delta,target,metric):
        contrasts.append({'comparison':label,'target':target,'metric':metric,'difference':float(delta.mean()),
                          'paired_donor_bootstrap_95':np.quantile(delta[boots].mean(1),[.025,.975]).tolist()})
    for target in ['MAIT','gdT']:
        for metric in ['AP','log_loss']:
            for family in ['logistic','MLP']:
                for rep in ['expression','PCA20','PCA50','AE20','AE50','warmAE20','warmAE50']:
                    a=vector(rep,family,target,metric)
                    means.append({'representation':rep,'family':family,'target':target,'metric':metric,
                                  'donor_mean':float(a.mean()),'by_donor':dict(zip(donors,a.tolist()))})
                    if rep!='expression':add(f'{rep} minus expression, {family}',a-vector('expression',family,target,metric),target,metric)
                    if rep.startswith('warm'):add(f'{rep} minus original AE{rep[6:]}, {family}',a-vector('AE'+rep[6:],family,target,metric),target,metric)
            for rep in ['expression','PCA20','PCA50','AE20','AE50','warmAE20','warmAE50']:
                add(rep+': neural minus linear',vector(rep,'MLP',target,metric)-vector(rep,'logistic',target,metric),target,metric)
    summary={'means':means,'contrasts':contrasts,'initialization_validation':reconstruction,
             'scope':'Exploratory seed-0 controls on eight donors, shared with preceding experiments. No claim of information-theoretic erasure or superposition.'}
    (DATA/'FINAL_CONTROL_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    audit={'status':'passed',**counts,'checks':['upstream audits','unchanged source hashes',
           'validation checkpoint and hyperparameter minima','cell IDs and labels','independent score recalculation',
           'saved-weight and preprocessing replay']}
    (DATA/'FINAL_CONTROL_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2));print(json.dumps(means,indent=2))

if __name__=='__main__':
    torch.set_num_threads(4)
    if '--wait' in sys.argv:
        deadline=time.monotonic()+7200
        while not all((DATA/f'final_controls_fold{i}/RESULTS.json').exists() for i in range(4)):
            if time.monotonic()>deadline:raise TimeoutError('Control fits did not finish within two hours')
            time.sleep(10)
    main()
