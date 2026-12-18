"""Held-out analysis after every main representation/readout is selected."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score

from build_raw_cache import ROOT,save_json,sha256
from study_core import dimensionality
from readouts import ap_with_null


def population_errors(truth,prediction,mean_prediction,mask):
    if not np.any(mask):
        return {'n':0}
    gene_error = ((prediction[mask]-truth[mask])**2).mean(0)
    constant = ((truth[mask]-mean_prediction)**2).mean(0)
    error,baseline = float(gene_error.mean()),float(constant.mean())
    return {'n':int(mask.sum()),'marker_mse':error,'mean_predictor_mse':baseline,
            'retention_score':1-error/baseline if baseline>0 else None,
            'per_gene_mse':gene_error.tolist(),'per_gene_mean_predictor_mse':constant.tolist()}


def marker_evaluation(x,W,b,markers,reference_markers,mean,labels,relu):
    pre = np.asarray(x@W.T)@W[:,markers]+b[markers]
    transform = (lambda a:np.maximum(a,0)) if relu else (lambda a:a)
    intact = transform(pre)
    truth = x[:,markers].toarray()
    masks = {'target':labels=='cDC2','reference':labels=='Pre-cDC','all':np.ones(len(labels),dtype=bool)}
    result = {'errors':{name:population_errors(truth,intact,mean[markers],mask) for name,mask in masks.items()},
              'cross_terms':{}}
    groups = {'target_markers':np.asarray(markers),'reference_markers':np.asarray(reference_markers),
              'remaining_genes':np.setdiff1d(np.arange(x.shape[1]),np.r_[markers,reference_markers])}
    for group,source in groups.items():
        coefficients = W[:,markers].T@W[:,source]
        coefficients[np.asarray(markers)[:,None]==source[None,:]]=0
        contribution = np.asarray(x[:,source]@coefficients.T)
        removed = transform(pre-contribution)
        replacement = transform(pre-contribution+mean[source]@coefficients.T)
        group_result = {}
        for name,mask in masks.items():
            if not mask.any():
                group_result[name] = {'n':0}
                continue
            intact_error = ((intact[mask]-truth[mask])**2).mean()
            group_result[name] = {'n':int(mask.sum()),
                'removed_minus_intact_mse':float(((removed[mask]-truth[mask])**2).mean()-intact_error),
                'mean_replaced_minus_intact_mse':float(((replacement[mask]-truth[mask])**2).mean()-intact_error),
                'mean_abs_contribution':float(np.abs(contribution[mask]).mean()),
                'mean_signed_contribution':float(contribution[mask].mean())}
        result['cross_terms'][group]=group_result
    return result


def main():
    assert Path.cwd().resolve()==ROOT
    main_path = ROOT/'results/main_fits_v1/SUMMARY.json'
    readout_path = ROOT/'results/readouts_v1/SUMMARY.json'
    main_fits = json.loads(main_path.read_text())
    readouts = json.loads(readout_path.read_text())
    assert main_fits['status']=='complete' and readouts['status']=='complete'
    assert readouts['main_fits_sha256']==sha256(main_path)
    assert main_fits['lock']['analysis_spec_sha256']==sha256(ROOT/'docs/ANALYSIS_SPEC.md')
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    qc = pd.read_csv(ROOT/'data/raw/hca_qc.csv.gz',index_col=0)
    labels = obs.AuthorCellType.to_numpy()
    target = labels=='cDC2'
    related = np.isin(labels,['cDC2','Pre-cDC'])
    lookup = {r['source_run']:r for r in readouts['records'] if r['source_run']!='input'}
    out = ROOT/'results/analysis_v1'
    out.mkdir(exist_ok=True)
    records = []
    for fold in range(3):
        folder = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(folder/'expression_log1p.npz')
        parts = np.load(folder/'partitions.npz')
        metadata = json.loads((folder/'manifest.json').read_text())
        mean = np.load(folder/'training_reference_mean.npy')
        markers = np.asarray(metadata['panel_local']['cDC2'])
        refs = np.asarray(metadata['panel_local']['Pre-cDC'])
        genes = np.r_[markers,refs]
        correlations = np.corrcoef(matrix[parts['train']][:,genes].toarray(),rowvar=False)
        np.save(out/f'fold_{fold}_input_marker_correlations.npy',correlations)
        depth_cut = float(np.median(qc.iloc[parts['train']].library_size))
        for fit in [r for r in main_fits['fits'] if r['fold']==fold]:
            name = Path(fit['run']).name
            destination = out/f'{name}.json'
            if destination.exists():
                records.append(json.loads(destination.read_text()))
                continue
            r = lookup[fit['run']]
            assert sha256(ROOT/r['readout_folder']/'scores.npz')==r['scores_sha256']
            scores = np.load(ROOT/r['readout_folder']/'scores.npz')
            saved = np.load(ROOT/fit['run']/'selected.npz')
            W,b = saved['W'].astype(float),saved['b'].astype(float)
            D,norms = dimensionality(W)
            med = float(np.median(norms[norms>0])) if np.any(norms>0) else 0.0
            gram_rows = W[:,markers].T@W
            diag = (W[:,markers]**2).sum(0)
            offdiag_power = np.maximum((gram_rows**2).sum(1)-diag**2,0)
            record = {k:fit[k] for k in ['fold','seed','width','width_role','condition','model','run']}
            record['geometry'] = {'A':float(D[markers].mean()),'marker_D':D[markers].tolist(),
                'marker_norms':norms[markers].tolist(),
                'marker_norm_to_median':np.divide(norms[markers],med,out=np.zeros(len(markers)),where=med>0).tolist(),
                'numerically_negligible_markers':int(sum((norms[markers]==0)|(norms[markers]<1e-6*med))),
                'marker_offdiagonal_power_fraction':np.divide(offdiag_power,offdiag_power+diag**2,out=np.zeros(len(markers)),where=(offdiag_power+diag**2)>0).tolist()}
            record['donors'] = {}
            for donor in metadata['test_donors']:
                rows = parts['test'][obs.donor_id.to_numpy()[parts['test']]==donor]
                related_rows = rows[related[rows]]
                donor_number = int(donor.split('BM')[-1])
                detail = marker_evaluation(matrix[rows].astype(float),W,b,markers,refs,mean,labels[rows],fit['model']=='relu')
                detail['identification'] = {}
                for family in ['linear','mlp']:
                    detail['identification'][family] = ap_with_null(target[related_rows],scores[family][related_rows],100000+donor_number)
                    detail['identification'][family]['all_cell_AP'] = float(average_precision_score(target[rows],scores[family][rows]))
                # Fixed stratifications, with an explicit support floor rather
                # than choosing convenient strata after observing AP.
                detail['strata'] = {}
                candidates = {'depth_below_training_median':qc.iloc[related_rows].library_size.to_numpy()<depth_cut,
                              'depth_at_or_above_training_median':qc.iloc[related_rows].library_size.to_numpy()>=depth_cut}
                if 'CyclePhase' in obs:
                    for value in sorted(obs.iloc[related_rows].CyclePhase.dropna().unique()):
                        candidates[f'cycle_{value}'] = obs.iloc[related_rows].CyclePhase.to_numpy()==value
                for label,mask in candidates.items():
                    rr = related_rows[mask]
                    npos,nneg = int(target[rr].sum()),int((~target[rr]).sum())
                    detail['strata'][label] = {'n_target':npos,'n_reference':nneg,'support_ok':min(npos,nneg)>=10}
                    if min(npos,nneg)>=10:
                        detail['strata'][label]['MLP_AP'] = float(average_precision_score(target[rr],scores['mlp'][rr]))
                        detail['strata'][label]['prevalence'] = npos/len(rr)
                record['donors'][donor] = detail
            save_json(destination,record)
            records.append(record)
            print(json.dumps({'evaluated':name,'completed':len(records)}),flush=True)
    save_json(out/'RESULTS.json',{'status':'complete','records':records,
                               'main_fits_sha256':sha256(main_path),'readouts_sha256':sha256(readout_path),
                               'analysis_spec_sha256':sha256(ROOT/'docs/ANALYSIS_SPEC.md'),
                               'script_sha256':sha256(Path(__file__))})


if __name__=='__main__':
    main()
