"""Known-feature measurement reference; CPU-only alongside width selection."""
import json
from pathlib import Path
import numpy as np
import torch
from build_raw_cache import ROOT,save_json,sha256
from study_core import synthetic_data,dimensionality,cross_term_outputs
from train_ae import fit_ae


def main():
    assert Path.cwd().resolve()==ROOT
    torch.set_num_threads(1)
    out = ROOT/'results/synthetic_reference_v1'
    out.mkdir(exist_ok=True)
    config_path = ROOT/'configs/TRAINING_LOCK.json'
    config = json.loads(config_path.read_text())
    records = []
    for seed in config['main_seeds']:
        data = synthetic_data(seed)
        for d in [8,32]:
            for condition in ['high','low']:
                folder = out/f's{seed}_d{d}_{condition}'
                if not (folder/'result.json').exists():
                    fit_ae(data[condition],data['validation'],d,seed,True,folder,
                           epochs=config['epochs'],lr=config['learning_rate'],batch=config['batch_size'],device='cpu',
                           metadata={'phase':'synthetic measurement reference','condition':condition,
                                     'training_lock_sha256':sha256(config_path)})
                arrays = np.load(folder/'selected.npz')
                W,b = arrays['W'].astype(float),arrays['b'].astype(float)
                x = data['test'].astype(float)
                prediction = np.maximum(x@W.T@W+b,0)
                D,norms = dimensionality(W)
                mse = ((prediction-x)**2).mean(0)
                constant_error = ((x-.025)**2).mean(0)
                intact,removed,mean_replaced,contrib = cross_term_outputs(x,W,b,[0],np.arange(1,32),True,data[condition].mean(0))
                active = x[:,0]>0
                delta = (removed[:,0]-x[:,0])**2-(intact[:,0]-x[:,0])**2
                record = {'seed':seed,'width':d,'condition':condition,
                          'target_nonzero_train':int(np.count_nonzero(data[condition][:,0])),
                          'feature_dimensionalities':D.tolist(),'column_norms':norms.tolist(),
                          'target_mse':float(mse[0]),'target_constant_mse':float(constant_error[0]),
                          'target_retention_skill':float(1-mse[0]/constant_error[0]),
                          'active_target_mse':float(((prediction[active,0]-x[active,0])**2).mean()),
                          'inactive_target_mse':float((prediction[~active,0]**2).mean()),
                          'cross_term_removed_minus_intact_mse_active':float(delta[active].mean()),
                          'cross_term_removed_minus_intact_mse_all':float(delta.mean()),
                          'mean_abs_cross_term_active':float(np.abs(contrib[active,0]).mean()),
                          'selected_epoch':json.loads((folder/'result.json').read_text())['best_epoch']}
                records.append(record)
                save_json(folder/'diagnostics.json',record)
                print(json.dumps({'synthetic_completed':{'seed':seed,'width':d,'condition':condition}}),flush=True)
    save_json(out/'SUMMARY.json',{'status':'complete','scope':'measurement reference, not biological H1/H2',
                                'fits':len(records),'records':records,'training_lock_sha256':sha256(config_path)})


if __name__=='__main__':
    main()
