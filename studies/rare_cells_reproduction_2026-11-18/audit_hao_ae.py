"""Audit saved AE predictions and paired comparisons without fitting models."""
from pathlib import Path
import json
import numpy as np
from scipy import sparse
import torch
from torch import nn
from audit_hao_readouts import ap, nll, digest

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'output/hao'

def main():
    assert json.loads((DATA/'RESULT_AUDIT.json').read_text())['status'] == 'passed'
    assert json.loads((DATA/'REFINED_RESULT_AUDIT.json').read_text())['status'] == 'passed'
    meta = np.load(DATA/'metadata.npz')
    cells = {c:i for i,c in enumerate(meta['cell_id'])}
    genes = {g:i for i,g in enumerate(meta['gene_id'])}
    x = sparse.load_npz(DATA/'log_tcells.npz')
    allrows = []
    count = {'readouts':0,'ae_models':0,'late_ae_checkpoints':0,'ae_rate_boundaries':0,
             'readout_boundaries':0,'model_replays':0}
    recon = []
    for fold in range(4):
        out = DATA/f'ae_fold{fold}'
        previous = DATA/f'readouts_fold{fold}'
        lock = json.loads((out/'LOCK.json').read_text())
        for name, h in lock['hashes'].items():
            assert digest(ROOT/name) == h
        assert lock['upstream_lock_sha256'] == digest(previous/'LOCK.json')
        result = json.loads((out/'RESULTS.json').read_text())
        assert len(result) == 24
        for seed in range(3):
            for width in [20,50]:
                sel = json.loads((out/f'selection_ae_seed{seed}_width{width}.json').read_text())
                chosen = sel['trials'][sel['selected_trial']]
                assert chosen['validation_mse'] == min(t['validation_mse'] for t in sel['trials'])
                assert chosen['selected_epoch'] in [t['epoch'] for t in chosen['curve']]
                assert abs(chosen['validation_mse'] - min(t['validation_donor_mse'] for t in chosen['curve'])) < 1e-7
                count['ae_models'] += 1
                count['late_ae_checkpoints'] += int(chosen['late_checkpoint_at_cap'])
                count['ae_rate_boundaries'] += int(sel['boundary'])
                rr = json.loads((out/f'reconstruction_seed{seed}_width{width}.json').read_text())
                for d,v in rr.items():
                    assert v['ae_mse'] >= 0 and v['mean_predictor_mse'] > 0
                    recon.append({'fold':fold,'seed':seed,'width':width,'donor':d,**v})
        for row in result:
            seed, width = row['seed'], int(row['representation'][2:])
            stem = f"{seed}_AE{width}_{row['target']}_{row['family']}"
            p = np.load(out/f'predictions_{stem}.npz')
            split = np.load(previous/f'split_seed{seed}.npz')
            assert np.array_equal(p['cell_id'], split['test_cells'])
            ix = np.array([cells[c] for c in p['cell_id']])
            assert np.array_equal(p['y'], (meta['celltype.l2'][ix] == row['target']).astype(int))
            assert np.isfinite(p['p']).all() and ((p['p']>=0)&(p['p']<=1)).all()
            for d,v in row['test'].items():
                k = p['donor']==d
                assert abs(ap(p['y'][k],p['p'][k])-v['AP']) < 1e-10
                assert abs(nll(p['y'][k],p['p'][k])-v['log_loss']) < 1e-6
            gi = np.array([genes[g] for g in split['genes']])
            xx = x[ix[:64]][:,gi].toarray()
            state = torch.load(out/f'ae_seed{seed}_width{width}.pt',map_location='cpu',weights_only=True)
            xx = xx @ state['W'].numpy().T
            scale = np.load(out/f'scale_seed{seed}_width{width}.npz')
            xx = xx[:,scale['variable']]
            xx -= scale['mean']; xx /= scale['scale']
            if row['family']=='logistic':
                m = np.load(out/f'model_{stem}.npz')
                eta = (xx @ m['coef'].T + m['intercept']).ravel()
                replay = 1/(1+np.exp(-np.clip(eta,-700,700)))
            else:
                m = nn.Sequential(nn.Linear(xx.shape[1],64),nn.ReLU(),nn.Linear(64,1))
                m.load_state_dict(torch.load(out/f'model_{stem}.pt',map_location='cpu',weights_only=True))
                with torch.no_grad():
                    replay = torch.sigmoid(m(torch.from_numpy(np.ascontiguousarray(xx)))).numpy().ravel()
            assert np.max(np.abs(replay-p['p'][:64])) < 2e-4, stem
            sel = json.loads((out/f'selection_{stem}.json').read_text())
            trials = [t for t in sel['trials'] if t.get('converged',True)]
            assert abs(sel['validation_loss']-min(t['validation_loss'] for t in trials)) < 1e-12
            count['readout_boundaries'] += int(sel['boundary_after_extension'])
            count['model_replays'] += 1
            count['readouts'] += 1
        allrows.extend(result)
        allrows.extend([r for r in json.loads((previous/'RESULTS.json').read_text())
                        if r['representation'] == 'expression'])
        allrows.extend(json.loads((DATA/f'pca_refined_fold{fold}/RESULTS.json').read_text()))
    values = {}
    for row in allrows:
        for d,v in row['test'].items():
            for metric in ['AP','log_loss']:
                key = (row['representation'],row['target'],row['family'],metric,d)
                values.setdefault(key,[]).append(v[metric])
    assert all(len(v)==3 for v in values.values())
    avg = {k:float(np.mean(v)) for k,v in values.items()}
    donors = sorted(set(meta['donor']))
    rng = np.random.default_rng(20261118)
    boots = rng.integers(0,8,size=(5000,8))
    means,contrasts = [],[]
    for target in ['MAIT','gdT']:
        for family in ['logistic','MLP']:
            for metric in ['AP','log_loss']:
                for width in [20,50]:
                    a = np.array([avg[f'AE{width}',target,family,metric,d] for d in donors])
                    means.append({'representation':f'AE{width}','target':target,'family':family,
                                  'metric':metric,'donor_mean':float(a.mean()),'by_donor':dict(zip(donors,a.tolist()))})
                    for base in ['expression',f'PCA{width}']:
                        b = np.array([avg[base,target,family,metric,d] for d in donors])
                        delta = a-b
                        ci = np.quantile(delta[boots].mean(1),[.025,.975]).tolist()
                        contrasts.append({'comparison':f'AE{width} minus {base}','target':target,
                            'family':family,'metric':metric,'difference':float(delta.mean()),
                            'paired_donor_bootstrap_95':ci,
                            'material_accessibility_loss':bool(metric=='AP' and delta.mean()<-.02 and ci[1]<0)})
    result = {'means':means,'contrasts':contrasts,'reconstruction_by_donor':recon,
              'interval_scope':'Exploratory paired donor bootstrap after seed averaging; eight donors; overlapping outer training folds.'}
    (DATA/'AE_SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n')
    report = {'status':'passed',**count,'checks':['upstream split audit passed','protocol/source hashes',
        'validation-only chosen settings and epochs','independent prediction score recalculation',
        'saved AE plus classifier replay on 64 cells per fit']}
    (DATA/'AE_RESULT_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    print(json.dumps(contrasts,indent=2))

if __name__=='__main__':
    torch.set_num_threads(4)
    main()
