"""Independent score/model audit and paired seed-0 label-supply comparisons."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse
from scipy.special import expit
import torch
from audit_hao_readouts import ap,nll,digest

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'

def main():
    for name in ['RESULT_AUDIT','REFINED_RESULT_AUDIT','AE_RESULT_AUDIT']:
        assert json.loads((DATA/f'{name}.json').read_text())['status']=='passed'
    meta=np.load(DATA/'metadata.npz');x=sparse.load_npz(DATA/'log_tcells.npz')
    ci={c:i for i,c in enumerate(meta['cell_id'])};gi={g:i for i,g in enumerate(meta['gene_id'])}
    full,limited={},{}
    counts={'models':0,'converged_candidates':0,'failed_candidates':0,'boundary_selections':0,'model_replays':0}
    for fold in range(4):
        out=DATA/f'full_labels_fold{fold}'
        lock=json.loads((out/'LOCK.json').read_text())
        for name,h in lock['hashes'].items():assert digest(ROOT/name)==h
        rows=json.loads((out/'RESULTS.json').read_text());assert len(rows)==10
        split=np.load(out/'split.npz')
        prior=np.load(DATA/f'readouts_fold{fold}/split_seed0.npz')
        assert set(split['training_cells'])==set(prior['representation_cells'])|set(prior['classifier_cells'])
        assert np.array_equal(split['test_cells'],prior['test_cells'])
        assert np.array_equal(split['validation_cells'],prior['validation_cells'])
        ds=[set(meta['donor'][[ci[c] for c in split[k]]]) for k in
            ['training_cells','validation_cells','test_cells']]
        assert not ds[0]&ds[1] and not ds[0]&ds[2] and not ds[1]&ds[2]
        for row in rows:
            rep,target=row['representation'],row['target'];stem=f'{rep}_{target}'
            p=np.load(out/f'predictions_{stem}.npz')
            assert np.array_equal(p['cell_id'],split['test_cells'])
            ix=np.array([ci[c] for c in p['cell_id']]);cols=np.array([gi[g] for g in split['genes']])
            assert np.array_equal(p['y'],(meta['celltype.l2'][ix]==target).astype(int))
            for d,v in row['test'].items():
                k=p['donor']==d
                assert abs(ap(p['y'][k],p['p'][k])-v['AP'])<1e-10
                assert abs(nll(p['y'][k],p['p'][k])-v['log_loss'])<1e-7
                for metric in ['AP','log_loss']:full[rep,target,metric,d]=v[metric]
            xx=x[ix[:64]][:,cols].toarray()
            if rep.startswith('PCA'):
                pc=np.load(DATA/f'pca_refined_fold{fold}/pca_seed0.npz');w=pc['components'][:int(rep[3:])]
                xx=xx@w.T-pc['mean']@w.T
            elif rep.startswith('AE'):
                state=torch.load(DATA/f'ae_fold{fold}/ae_seed0_width{int(rep[2:])}.pt',map_location='cpu',weights_only=True)
                xx=xx@state['W'].numpy().T
            scale=np.load(out/f'scale_{rep}.npz');xx=xx[:,scale['variable']]
            xx-=scale['mean'];xx/=scale['scale'];xx=xx.astype(np.float64)
            model=np.load(out/f'model_{stem}.npz')
            replay=expit(xx@model['coef']+model['intercept'])
            assert np.max(np.abs(replay-p['p'][:64]))<2e-4,stem
            sel=json.loads((out/f'selection_{stem}.json').read_text())
            valid=[t for t in sel['trials'] if t['converged']]
            assert abs(sel['validation_loss']-min(t['validation_loss'] for t in valid))<1e-12
            assert all(t['attempts'][-1]['gradient_inf']<=1e-6 for t in valid)
            counts['converged_candidates']+=len(valid)
            counts['failed_candidates']+=len(sel['trials'])-len(valid)
            counts['boundary_selections']+=int(sel['boundary_after_extension'])
            counts['models']+=1;counts['model_replays']+=1
        for dirname in [f'readouts_fold{fold}',f'pca_refined_fold{fold}',f'ae_fold{fold}']:
            for row in json.loads((DATA/dirname/'RESULTS.json').read_text()):
                if row['seed']!=0 or row['family']!='logistic':continue
                if dirname.startswith('readouts') and row['representation']!='expression':continue
                for d,v in row['test'].items():
                    for metric in ['AP','log_loss']:limited[row['representation'],row['target'],metric,d]=v[metric]
    donors=sorted(set(meta['donor']));rng=np.random.default_rng(20261118)
    boots=rng.integers(0,8,size=(5000,8));contrasts=[];means=[]
    def add(label,delta,target,metric):
        contrasts.append({'comparison':label,'target':target,'metric':metric,
                          'difference':float(delta.mean()),
                          'paired_donor_bootstrap_95':np.quantile(delta[boots].mean(1),[.025,.975]).tolist()})
    for target in ['MAIT','gdT']:
        for metric in ['AP','log_loss']:
            reference=np.array([full['expression',target,metric,d] for d in donors])
            old_reference=np.array([limited['expression',target,metric,d] for d in donors])
            for rep in ['expression','PCA20','PCA50','AE20','AE50']:
                a=np.array([full[rep,target,metric,d] for d in donors]);b=np.array([limited[rep,target,metric,d] for d in donors])
                means.append({'representation':rep,'target':target,'metric':metric,
                              'full_labels_donor_mean':float(a.mean()),'labels500_seed0_donor_mean':float(b.mean()),
                              'full_labels_by_donor':dict(zip(donors,a.tolist()))})
                add(rep+': full labels minus 500 labels',a-b,target,metric)
                if rep!='expression':
                    add(rep+' minus expression, full labels',a-reference,target,metric)
                    add(rep+': change in compression gap with full labels',(a-reference)-(b-old_reference),target,metric)
    summary={'means':means,'contrasts':contrasts,
             'scope':'Exploratory seed-0 full-supervision sensitivity; eight donors; overlaps representation-training cells; no new independent confirmation.'}
    (DATA/'LABEL_SUPPLY_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    report={'status':'passed',**counts,'checks':['upstream audits','source/protocol hashes',
        'exact fitting-cell union and held-out donors','scores and model replay',
        'validation-only optimum among converged candidates','gradient tolerance']}
    (DATA/'LABEL_SUPPLY_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));print(json.dumps(summary['means'],indent=2))

if __name__=='__main__':main()
