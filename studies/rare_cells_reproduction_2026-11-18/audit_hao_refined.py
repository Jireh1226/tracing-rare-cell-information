"""Audit the numerical PCA correction and reproduce all scores from saved predictions."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse
import torch
from torch import nn
from audit_hao_readouts import ap,nll,digest,summarize

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'

def main():
    assert json.loads((DATA/'RESULT_AUDIT.json').read_text())['status']=='passed'
    meta=np.load(DATA/'metadata.npz');x=sparse.load_npz(DATA/'log_tcells.npz')
    ci={c:i for i,c in enumerate(meta['cell_id'])};gi={g:i for i,g in enumerate(meta['gene_id'])}
    rows=[];counts={'models':0,'pca_bases':0,'boundary_selections':0}
    for fold in range(4):
        out=DATA/f'pca_refined_fold{fold}';old=DATA/f'readouts_fold{fold}'
        lock=json.loads((out/'LOCK.json').read_text())
        for name,h in lock['hashes'].items():assert digest(ROOT/name)==h
        result=json.loads((out/'RESULTS.json').read_text());assert len(result)==24
        for seed in range(3):
            check=json.loads((out/f'numerics_seed{seed}.json').read_text())
            assert check['passed'] and check['max_relative_eigen_residual']<1e-4
            counts['pca_bases']+=1
        for r in result:
            seed=r['seed'];width=int(r['representation'][3:])
            stem=f"{seed}_PCA{width}_{r['target']}_{r['family']}"
            p=np.load(out/f'predictions_{stem}.npz')
            split=np.load(old/f'split_seed{seed}.npz')
            assert np.array_equal(p['cell_id'],split['test_cells'])
            ix=np.array([ci[c] for c in p['cell_id']]);cols=np.array([gi[g] for g in split['genes']])
            assert np.array_equal(p['y'],(meta['celltype.l2'][ix]==r['target']).astype(int))
            assert np.isfinite(p['p']).all() and ((p['p']>=0)&(p['p']<=1)).all()
            for d,v in r['test'].items():
                k=p['donor']==d
                assert abs(ap(p['y'][k],p['p'][k])-v['AP'])<1e-10
                assert abs(nll(p['y'][k],p['p'][k])-v['log_loss'])<1e-6
            xx=x[ix[:64]][:,cols].toarray();pc=np.load(out/f'pca_seed{seed}.npz')
            xx=xx@pc['components'].T-pc['mean']@pc['components'].T;xx=xx[:,:width]
            scale=np.load(out/f'scale_seed{seed}_width{width}.npz')
            xx=xx[:,scale['variable']];xx-=scale['mean'];xx/=scale['scale']
            if r['family']=='logistic':
                m=np.load(out/f'model_{stem}.npz');eta=(xx@m['coef'].T+m['intercept']).ravel()
                replay=1/(1+np.exp(-np.clip(eta,-700,700)))
            else:
                m=nn.Sequential(nn.Linear(xx.shape[1],64),nn.ReLU(),nn.Linear(64,1))
                m.load_state_dict(torch.load(out/f'model_{stem}.pt',map_location='cpu',weights_only=True))
                with torch.no_grad():replay=torch.sigmoid(m(torch.from_numpy(np.ascontiguousarray(xx)))).numpy().ravel()
            assert np.max(np.abs(replay-p['p'][:64]))<2e-4,stem
            sel=json.loads((out/f'selection_{stem}.json').read_text())
            valid=[t for t in sel['trials'] if t.get('converged',True)]
            assert abs(sel['validation_loss']-min(t['validation_loss'] for t in valid))<1e-12
            counts['boundary_selections']+=int(sel['boundary_after_extension']);counts['models']+=1
        rows.extend(result)
        rows.extend([r for r in json.loads((old/'RESULTS.json').read_text()) if r['representation']=='expression'])
    summary=summarize(rows)
    (DATA/'REFINED_SUMMARY.json').write_text(json.dumps(summary,indent=2)+'\n')
    report={'status':'passed',**counts,'checks':['upstream donor/sampling audit',
         'training eigen residual and orthogonality','source hashes','scores and labels',
         'saved model prediction replay','validation-optimal selection']}
    (DATA/'REFINED_RESULT_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2));print(json.dumps(summary['contrasts'],indent=2))

if __name__=='__main__':
    torch.set_num_threads(4);main()
