"""Complete readout selection before the held-out analysis stage."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from build_raw_cache import ROOT,save_json,sha256
from readouts import fit_readouts


def main():
    assert Path.cwd().resolve()==ROOT
    summary_path = ROOT/'results/main_fits_v1/SUMMARY.json'
    main_results = json.loads(summary_path.read_text())
    assert main_results['status']=='complete'
    assert main_results['lock']['analysis_spec_sha256']==sha256(ROOT/'docs/ANALYSIS_SPEC.md')
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    target = (obs.AuthorCellType=='cDC2').to_numpy()
    related = obs.AuthorCellType.isin(['cDC2','Pre-cDC']).to_numpy()
    out = ROOT/'results/readouts_v1'
    out.mkdir(exist_ok=True)
    records = []
    for fold in range(3):
        data_folder = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(data_folder/'expression_log1p.npz')
        parts = np.load(data_folder/'partitions.npz')
        fits = [r for r in main_results['fits'] if r['fold']==fold]
        for fit in fits:
            source = ROOT/fit['run']/'selected.npz'
            assert sha256(source)==fit['selected_sha256']
            W = np.load(source)['W']
            features = np.asarray(matrix@W.T,dtype=np.float32)
            name = Path(fit['run']).name
            folder = out/name
            start = time.monotonic()
            fit_readouts(features,target,parts['probe'],parts['validation'],related,fit['seed'],folder)
            record = {'source_run':fit['run'],'readout_folder':str(folder.relative_to(ROOT)),
                      'selected_representation_sha256':fit['selected_sha256'],
                      'scores_sha256':sha256(folder/'scores.npz'),
                      'selection_sha256':sha256(folder/'selection.json'),'seconds_this_attempt':time.monotonic()-start}
            records.append(record)
            save_json(out/'progress.json',{'complete_including_input_references':len(records),'planned_including_input_references':150,'last':record})
            print(json.dumps({'readouts_completed_including_input_references':len(records),'run':name,'seconds':record['seconds_this_attempt']}),flush=True)
        # The same input-space reference, labels and tuning grid diagnose how
        # much identification is already accessible before compression.
        input_features = matrix.toarray()
        for seed in range(5):
            folder = out/f'input_f{fold}_s{seed}'
            start = time.monotonic()
            fit_readouts(input_features,target,parts['probe'],parts['validation'],related,seed,folder)
            records.append({'source_run':'input','fold':fold,'seed':seed,
                            'readout_folder':str(folder.relative_to(ROOT)),
                            'scores_sha256':sha256(folder/'scores.npz'),
                            'selection_sha256':sha256(folder/'selection.json'),'seconds_this_attempt':time.monotonic()-start})
    save_json(out/'SUMMARY.json',{'status':'complete','records':records,'main_fits_sha256':sha256(summary_path),
                                'readout_code_sha256':sha256(ROOT/'scripts/readouts.py'),
                                'scope':'validation-selected readouts; no held-out outcome comparisons yet'})


if __name__=='__main__':
    main()
