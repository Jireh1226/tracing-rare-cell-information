"""The approved validation-only capacity selection, without geometry outcomes."""
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from build_raw_cache import ROOT, save_json, sha256
from train_ae import fit_ae


def main():
    assert Path.cwd().resolve()==ROOT
    assert json.loads((ROOT/'manifests/preparation_audit.json').read_text())['status']=='passed'
    config_path = ROOT/'configs/TRAINING_LOCK.json'
    config = json.loads(config_path.read_text())
    out = ROOT/'results/width_selection_v1'
    out.mkdir(exist_ok=True)
    summary = []
    for fold in range(3):
        folder = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(folder/'expression_log1p.npz')
        partitions = np.load(folder/'partitions.npz')
        val = matrix[partitions['validation']].toarray()
        values = {d:[] for d in config['width_candidates']}
        mean_errors = []
        for seed in config['width_seeds']:
            rows_path = folder/f'width_sample_{seed}.npy'
            train = matrix[np.load(rows_path)].toarray()
            mean = train.mean(axis=0,dtype=np.float64)
            mean_errors.append(float(((val.astype(np.float64)-mean)**2).mean()))
            for width in config['width_candidates']:
                run = out/f'f{fold}_s{seed}_d{width}'
                if (run/'result.json').exists():
                    result = json.loads((run/'result.json').read_text())
                    saved = json.loads((run/'config.json').read_text())
                    assert saved['metadata']['training_lock_sha256']==sha256(config_path)
                else:
                    result = fit_ae(train,val,width,seed,True,run,
                        epochs=config['epochs'],lr=config['learning_rate'],batch=config['batch_size'],
                        metadata={'phase':'width selection; no geometry/test/readout', 'fold':fold,
                                  'sample_sha256':sha256(rows_path),'training_lock_sha256':sha256(config_path)})
                values[width].append(result['best_validation_mse'])
                print(json.dumps({'phase':'width_selection_completed_fit','fold':fold,'seed':seed,
                                  'width':width,'validation_mse':result['best_validation_mse'],'seconds':result['seconds']}),flush=True)
        E = {d:float(np.mean(v)) for d,v in values.items()}
        E0 = float(np.mean(mean_errors))
        best = min(E.values())
        chosen = []
        if np.isfinite(list(E.values())).all() and best<E0:
            for fraction in config['width_targets']:
                chosen.append(min(d for d in E if E[d]<=E0-fraction*(E0-best)))
        passed = len(chosen)==2 and chosen[0]!=chosen[1]
        record = {'fold':fold,'mean_predictor_errors':mean_errors,'E0':E0,'validation_errors':values,
                  'E':E,'selected_widths':chosen,'gate_passed':passed,
                  'best_at_upper_boundary':min(E,key=E.get)==max(E)}
        summary.append(record)
        save_json(out/f'fold_{fold}_selection.json',record)
        print(json.dumps({'fold_selection':record}),flush=True)
        # Finish no further scientific step on a failed rule. Other-fold data
        # cannot be used to manufacture a substitute width for this fold.
        if not passed:
            save_json(out/'SUMMARY.json',{'status':'requires_owner_amendment','folds':summary,'training_lock_sha256':sha256(config_path)})
            return
    save_json(out/'SUMMARY.json',{'status':'passed','folds':summary,'training_lock_sha256':sha256(config_path)})


if __name__=='__main__':
    main()
