"""Approved biological grid; no held-out outcomes or geometry summaries."""
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from build_raw_cache import ROOT,save_json,sha256
from study_core import weighted_pca
from train_ae import fit_ae


def main():
    assert Path.cwd().resolve()==ROOT
    selection_path = ROOT/'results/width_selection_v1/SUMMARY.json'
    selections = json.loads(selection_path.read_text())
    if selections['status']!='passed':
        raise RuntimeError('Width-selection gate has not passed; no main fits authorized by this driver')
    config_path = ROOT/'configs/TRAINING_LOCK.json'
    analysis_path = ROOT/'docs/ANALYSIS_SPEC.md'
    config = json.loads(config_path.read_text())
    assert selections['training_lock_sha256']==sha256(config_path)
    out = ROOT/'results/main_fits_v1'
    out.mkdir(exist_ok=True)
    main_spec = {'training_lock_sha256':sha256(config_path),'analysis_spec_sha256':sha256(analysis_path),
                 'width_selection_sha256':sha256(selection_path),
                 'fitter_sha256':sha256(ROOT/'scripts/train_ae.py'),'core_sha256':sha256(ROOT/'scripts/study_core.py'),
                 'driver_sha256':sha256(Path(__file__))}
    if (out/'lock.json').exists():
        assert json.loads((out/'lock.json').read_text())==main_spec
    else:
        save_json(out/'lock.json',main_spec)
    records = []
    for fold in range(3):
        folder = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(folder/'expression_log1p.npz')
        partitions = np.load(folder/'partitions.npz')
        val = matrix[partitions['validation']].toarray()
        widths = selections['folds'][fold]['selected_widths']
        assert len(widths)==2 and widths[0]!=widths[1]
        for seed in config['main_seeds']:
            sample_path = folder/f'samples_seed_{seed}.npz'
            samples = np.load(sample_path)
            for condition in ['high','low','weighted']:
                train = matrix[samples[condition]].toarray()
                weights = samples['weights'] if condition=='weighted' else None
                for wi,width in enumerate(widths):
                    for relu in ([True,False] if wi==0 else [True]):
                        kind = 'relu' if relu else 'linear'
                        run = out/f'f{fold}_s{seed}_d{width}_{condition}_{kind}'
                        if (run/'result.json').exists():
                            result = json.loads((run/'result.json').read_text())
                            saved = json.loads((run/'config.json').read_text())
                            assert saved['metadata']['main_lock']==main_spec
                        else:
                            result = fit_ae(train,val,width,seed,relu,run,weights=weights,
                                epochs=config['epochs'],lr=config['learning_rate'],batch=config['batch_size'],
                                metadata={'phase':'main biological fit; test not evaluated','fold':fold,'condition':condition,
                                          'width_role':'primary' if wi==0 else 'sensitivity',
                                          'sample_sha256':sha256(sample_path),'main_lock':main_spec})
                        record = {'fold':fold,'seed':seed,'width':width,'width_role':'primary' if wi==0 else 'sensitivity',
                                  'condition':condition,'model':kind,'run':str(run.relative_to(ROOT)),**result}
                        if not relu:
                            pca_path = run/'pca_check.json'
                            if not pca_path.exists():
                                timer = time.monotonic()
                                wp = np.ones(len(train)) if weights is None else weights
                                mean = np.average(train.astype(np.float64),axis=0,weights=wp)
                                # One extra component supplies the cutoff eigengap.
                                Wplus,bplus,eigenvalues,lossplus = weighted_pca(train,width+1,wp)
                                W = Wplus[:width].copy()
                                b = mean-(mean@W.T)@W
                                optimum = lossplus+eigenvalues[-1]/train.shape[1]
                                mean_error = float(np.average(((train-mean)**2).mean(1),weights=wp))
                                pca = {'train_mse':optimum,'mean_train_mse':mean_error,
                                       'eigenvalues_including_next':eigenvalues.tolist(),
                                       'cutoff_eigengap':float(eigenvalues[-2]-eigenvalues[-1]),
                                       'final_relative_excess':(result['final_train_mse']-optimum)/(mean_error-optimum),
                                       'selected_relative_excess':(result['selected_train_mse']-optimum)/(mean_error-optimum),
                                       'seconds':time.monotonic()-timer}
                                pca['optimization_warning'] = pca['final_relative_excess']>.05
                                np.savez_compressed(run/'pca_reference.npz',W=W,b=b,eigenvalues=eigenvalues)
                                save_json(pca_path,pca)
                            record['pca_check'] = json.loads(pca_path.read_text())
                        records.append(record)
                        save_json(out/'progress.json',{'completed':len(records),'planned':135,'last':record})
                        print(json.dumps({'completed':len(records),'planned':135,'run':run.name,
                                          'seconds':result['seconds']}),flush=True)
    assert len(records)==135
    save_json(out/'SUMMARY.json',{'status':'complete','fits':records,'lock':main_spec,
                                'scope':'fitting only; main held-out analysis follows without retuning'})


if __name__=='__main__':
    main()
