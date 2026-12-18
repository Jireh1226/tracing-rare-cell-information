"""Training-only preprocessing and paired cell manifests; no model fitting."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from build_raw_cache import ROOT, save_json, sha256
from study_core import paired_draws, restored_weights, stratified_draw

SPLITS = [([1,2,4,5],[6],[3,7,8]),([2,3,4,5,7],[8],[1,6]),([3,6,7,8],[1],[2,4,5])]


def normalize(raw):
    lib = np.asarray(raw.sum(axis=1)).ravel().astype(np.float64)
    assert (lib > 0).all()
    out = raw.astype(np.float64)
    out.data *= np.repeat(10000.0/lib,np.diff(out.indptr))
    return out


def dispersion_scores(linear_normalized):
    """Original-Seurat dispersion score, not Seurat-v3 count variance.

    Equations/edge handling checked against Scanpy 1.10.4's public definition.
    Our stable gene-ID tie rule, rather than a tied cutoff, fixes exactly G genes.
    """
    n = linear_normalized.shape[0]
    means = np.asarray(linear_normalized.mean(axis=0)).ravel()
    second = np.asarray(linear_normalized.power(2).mean(axis=0)).ravel()
    variance = np.maximum(second-means**2,0)*n/(n-1)
    logdisp = np.full_like(means,np.nan)
    good = (means > 0) & (variance > 0)
    logdisp[good] = np.log(variance[good]/means[good])
    table = pd.DataFrame({'mean':np.log1p(means),'logdisp':logdisp})
    table['bin'] = pd.cut(table['mean'],20)
    stats = table.groupby('bin',observed=True).logdisp.agg(['mean','std'])
    singleton = stats['std'].isna()
    stats.loc[singleton,'std'] = stats.loc[singleton,'mean']
    stats.loc[singleton,'mean'] = 0
    mapped = stats.loc[table['bin']].reset_index(drop=True)
    with np.errstate(divide='ignore',invalid='ignore'):
        scores = (logdisp-mapped['mean'].to_numpy())/mapped['std'].to_numpy()
    return scores,means,variance


def marker_panels(logx, rows, donors, labels, genes, training_donors):
    means,detect = {},{}
    counts = {}
    for label in ['cDC2','Pre-cDC']:
        means[label],detect[label],counts[label] = [],[],[]
        for donor in training_donors:
            selected = rows[(donors[rows]==donor)&(labels[rows]==label)]
            assert len(selected) >= 20
            mat = logx[selected]
            means[label].append(np.asarray(mat.mean(axis=0)).ravel())
            detect[label].append(np.asarray((mat>0).mean(axis=0)).ravel())
            counts[label].append(len(selected))
        means[label],detect[label] = np.asarray(means[label]),np.asarray(detect[label])
    symbols = genes.gene_symbols.fillna('').astype(str)
    allowed = ~symbols.str.upper().str.match(r'^(MT-|RPL|RPS)').to_numpy()
    diff = means['cDC2']-means['Pre-cDC']
    panels = {}
    for label,delta in [('cDC2',diff),('Pre-cDC',-diff)]:
        eligible = np.flatnonzero(allowed & (delta>0).all(0) & (detect[label]>=.1).all(0))
        med = np.median(delta,axis=0)
        chosen = sorted(eligible,key=lambda j:(-med[j],str(genes.index[j])))[:20]
        if len(chosen) < 2:
            raise RuntimeError(f'Insufficient supported markers for {label}')
        panels[label] = {'indices':list(map(int,chosen)), 'eligible':len(eligible),
            'genes':[{'id':str(genes.index[j]),'symbol':str(symbols.iloc[j]),
                      'median_difference':float(med[j]),'minimum_detection':float(detect[label][:,j].min())} for j in chosen]}
    return panels,counts


def main():
    assert Path.cwd().resolve()==ROOT and ROOT.stat().st_uid==os.getuid()
    os.umask(0o077)
    out = ROOT/'data/processed'
    done = ROOT/'manifests/preparation.json'
    if done.exists():
        print('Preparation manifest already exists; retaining it.',flush=True)
        return
    rawdir = ROOT/'data/raw'
    receipt = json.loads((ROOT/'manifests/raw_cache.json').read_text())
    assert sha256(rawdir/'hca_counts.npz') == receipt['counts_sha256']
    obs = pd.read_csv(rawdir/'hca_observations.csv.gz',index_col=0,low_memory=False)
    genes = pd.read_csv(rawdir/'gene_metadata.csv.gz',index_col=0)
    raw = sparse.load_npz(rawdir/'hca_counts.npz')
    linear = normalize(raw)
    logx = linear.copy()
    np.log1p(logx.data,out=logx.data)
    donors,labels = obs.donor_id.to_numpy(),obs.AuthorCellType.to_numpy()
    records = []
    for fold,(train0,val0,test0) in enumerate(SPLITS):
        folder = out/f'fold_{fold}'
        folder.mkdir(exist_ok=True)
        train,val,test = [[f'HCA_BM_BM{i}' for i in numbers] for numbers in [train0,val0,test0]]
        train_rows = np.flatnonzero(np.isin(donors,train))
        val_rows = np.flatnonzero(np.isin(donors,val))
        test_rows = np.flatnonzero(np.isin(donors,test))
        target_rows = train_rows[labels[train_rows]=='cDC2']
        reference_rows = train_rows[labels[train_rows]=='Pre-cDC']
        other_rows = train_rows[~np.isin(labels[train_rows],['cDC2','Pre-cDC'])]
        probe = np.sort(np.concatenate([
            stratified_draw(target_rows,donors,labels,100,44100+fold),
            stratified_draw(reference_rows,donors,labels,100,44200+fold),
            stratified_draw(other_rows,donors,labels,300,44300+fold)]))
        remaining = np.setdiff1d(train_rows,probe)
        assert len(probe)==500 and len(np.unique(probe))==500
        assert not set(probe)&set(remaining)
        panels,counts = marker_panels(logx,remaining,donors,labels,genes,train)
        score,means,variance = dispersion_scores(linear[remaining])
        ranked = sorted(np.flatnonzero(np.isfinite(score)&(means>0)),key=lambda j:(-score[j],str(genes.index[j])))
        chosen = list(dict.fromkeys(panels['cDC2']['indices']+panels['Pre-cDC']['indices']+list(map(int,ranked))))[:2000]
        assert len(chosen)==2000
        # Store gene order in original source order, independent of marker rank.
        selected = np.sort(chosen)
        lookup = {int(j):i for i,j in enumerate(selected)}
        panel_local = {label:[lookup[j] for j in panel['indices']] for label,panel in panels.items()}
        table = genes.iloc[selected].copy()
        table['source_column'] = selected
        table['dispersion_score'] = score[selected]
        table.to_csv(folder/'genes.csv')
        sparse.save_npz(folder/'expression_log1p.npz',logx[:,selected].astype(np.float32))
        ref_mean = np.asarray(logx[remaining][:,selected].mean(axis=0)).ravel()
        np.save(folder/'training_reference_mean.npy',ref_mean)
        np.savez_compressed(folder/'partitions.npz',train=remaining,probe=probe,validation=val_rows,test=test_rows)
        sampling = []
        for seed in range(5):
            draws = paired_draws(remaining,donors,labels,20000,seed+1000*fold)
            lo,hi = draws['low'],draws['high']
            assert not set(lo)&set(probe) and not set(hi)&set(probe)
            assert set(lo[labels[lo]=='cDC2']) <= set(hi[labels[hi]=='cDC2'])
            assert set(hi[labels[hi]!='cDC2']) <= set(lo[labels[lo]!='cDC2'])
            weights = restored_weights(labels[lo]=='cDC2')
            path = folder/f'samples_seed_{seed}.npz'
            np.savez_compressed(path,low=lo,high=hi,weighted=lo,weights=weights)
            sampling.append({'seed':seed,'sha256':sha256(path),'n':len(lo),
                             'low_target':int(sum(labels[lo]=='cDC2')),'high_target':int(sum(labels[hi]=='cDC2')),
                             'weighted_target_share':float(weights[labels[lo]=='cDC2'].sum()/weights.sum())})
        for seed in [100,101,102]:
            natural = stratified_draw(remaining,donors,labels,20000,seed+1000*fold)
            np.save(folder/f'width_sample_{seed}.npy',natural)
        record = {'fold':fold,'train_donors':train,'validation_donors':val,'test_donors':test,
                  'probe_ids':obs.index[probe].tolist(),'probe_rows':probe.tolist(),
                  'preprocessing_rows':remaining.tolist(),'preprocessing_count':len(remaining),
                  'gene_ids':genes.index[selected].tolist(),'panels':panels,'panel_local':panel_local,
                  'remaining_marker_population_counts':counts,'sampling':sampling,
                  'expression_sha256':sha256(folder/'expression_log1p.npz'),
                  'partitions_sha256':sha256(folder/'partitions.npz'),
                  'models_fitted':0}
        save_json(folder/'manifest.json',record)
        records.append({k:record[k] for k in ['fold','train_donors','validation_donors','test_donors','preprocessing_count','panels','sampling','models_fitted']})
        print(json.dumps({'fold':fold,'genes':len(selected),'target_markers':len(panel_local['cDC2']),
                          'reference_markers':len(panel_local['Pre-cDC']),'sampling_checks':'passed'}),flush=True)
    save_json(done,{'source_cache_sha256':receipt['counts_sha256'],'folds':records,
                    'test_expression_role':'row-wise fixed transformation only; no selection or evaluation',
                    'script_sha256':sha256(Path(__file__))})


if __name__=='__main__':
    main()
