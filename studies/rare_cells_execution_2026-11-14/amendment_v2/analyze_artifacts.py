"""Analyze all markers and matched checkpoints without selecting new models."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t
from threadpoolctl import threadpool_limits

from common import digest, geometry, guard, now, save


def interval(values):
    values = np.asarray(values, dtype=float)
    assert np.isfinite(values).all() and len(values) >= 2
    mean = values.mean()
    half = t.ppf(.975,len(values)-1)*values.std(ddof=1)/np.sqrt(len(values))
    return {'mean':mean,'lower':mean-half,'upper':mean+half,'n_seeds':len(values),
            'seed_values':values.tolist()}


def exposure(root, out):
    obs = pd.read_csv(root / 'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels = obs.AuthorCellType.to_numpy()
    records = []
    for fold in range(3):
        folder = root / f'data/processed/fold_{fold}'
        meta = json.loads((folder/'manifest.json').read_text())
        markers = np.asarray(meta['panel_local']['cDC2'])
        genes = pd.read_csv(folder/'genes.csv',index_col=0)
        x = sparse.load_npz(folder/'expression_log1p.npz')[:,markers].toarray()
        for seed in range(5):
            samples = np.load(folder/f'samples_seed_{seed}.npz')
            for condition in ['high','low']:
                rows = samples[condition]
                detected = x[rows]>0
                target = labels[rows]=='cDC2'
                fraction = np.divide(detected[target].sum(0),detected.sum(0),
                    out=np.zeros(len(markers)),where=detected.sum(0)>0)
                for k,j in enumerate(markers):
                    records.append({'fold':fold,'seed':seed,'condition':condition,
                        'gene':str(genes.gene_symbols.iloc[j]),'gene_id':str(genes.index[j]),
                        'detection':detected[:,k].mean(),'target_expressor_fraction':fraction[k],
                        'mean_expression':x[rows,k].mean(),
                        'target_mean_expression':x[rows[target],k].mean(),
                        'non_target_mean_expression':x[rows[~target],k].mean()})
    df = pd.DataFrame(records)
    df.to_csv(out/'exposure.csv',index=False)
    group = df[df.condition=='high'].groupby(['fold','gene_id']).target_expressor_fraction.mean()
    subsets = {str(f):[str(g) for (ff,g),v in group.items() if ff==f and v>=.5] for f in range(3)}
    save(out/'target_dominated_subset.json',{'definition':'mean high-pool fraction of expressing cells >= 0.5',
        'scope':'training-only definition; exploratory after seeing review; original panel unchanged',
        'fold_gene_ids':subsets})
    return obs, subsets


def collect(root, source, out, obs, subsets):
    records = json.loads((root/('results/main_fits_v1/SUMMARY.json' if source=='original'
                               else 'amendment_v2/zero/SUMMARY.json')).read_text())['fits']
    geo_rows, error_rows, trajectory = [], [], []
    donors, labels = obs.donor_id.to_numpy(), obs.AuthorCellType.to_numpy()
    for fold in range(3):
        folder = root/f'data/processed/fold_{fold}'
        meta = json.loads((folder/'manifest.json').read_text())
        markers = np.asarray(meta['panel_local']['cDC2'])
        genes = pd.read_csv(folder/'genes.csv',index_col=0)
        x = sparse.load_npz(folder/'expression_log1p.npz')
        parts = np.load(folder/'partitions.npz')
        test = parts['test'][labels[parts['test']]=='cDC2']
        xt = x[test].astype(np.float64)
        truth = xt[:,markers].toarray()
        reference = np.load(folder/'training_reference_mean.npy')[markers]
        for fit in [r for r in records if r['fold']==fold]:
            run = root/fit['run']
            assert digest(run/'selected.npz') == fit['selected_sha256']
            paths = [('selected',run/'selected.npz')]+[(str(e),run/f'checkpoint_{e:04d}.npz') for e in [25,50,100,200,400]]
            if source=='original' and fit['model']=='linear':
                paths += [('pca',run/'pca_reference.npz')]
            history = [json.loads(l) for l in (run/'history.jsonl').read_text().splitlines()]
            for checkpoint,path in paths:
                arrays = np.load(path)
                W,b = arrays['W'].astype(float),arrays['b'].astype(float)
                g = geometry(W,markers)
                base = {k:fit[k] for k in ['fold','seed','width','model','condition']}
                if checkpoint=='pca':
                    base['model'] = 'pca'
                epoch = int(checkpoint) if checkpoint.isdigit() else fit['best_epoch'] if checkpoint=='selected' else -1
                base.update(checkpoint=checkpoint if checkpoint!='pca' else 'selected',epoch=epoch)
                tr = base | {k:g[k] for k in ['all_D_sum','all_leverage_sum','rank','weight_norm_squared']}
                tr['A'] = float(g['D'].mean())
                tr['validation_mse'] = history[epoch]['validation_mse'] if epoch>=0 else None
                tr['train_mse'] = history[epoch]['train_mse'] if epoch>=0 else None
                trajectory.append(tr)
                if checkpoint not in ['selected','200','400','pca']:
                    continue
                for k,j in enumerate(markers):
                    geo_rows.append(base | {'gene':str(genes.gene_symbols.iloc[j]),'gene_id':str(genes.index[j]),
                        'target_dominated':str(genes.index[j]) in subsets[str(fold)],
                        **{name:float(g[name][k]) for name in ['D','norm','leverage','restricted_D','outside_fraction']}})
                pred = (xt @ W.T) @ W[:,markers]+b[markers]
                if fit['model']=='relu':
                    pred = np.maximum(pred,0)
                squared = (pred-truth)**2
                constant = (truth-reference)**2
                for donor in meta['test_donors']:
                    mask = donors[test]==donor
                    mse, meanmse = squared[mask].mean(0),constant[mask].mean(0)
                    assert (meanmse>0).all()
                    for k,j in enumerate(markers):
                        error_rows.append(base | {'donor':donor,'n_cells':int(mask.sum()),
                            'gene':str(genes.gene_symbols.iloc[j]),'gene_id':str(genes.index[j]),
                            'target_dominated':str(genes.index[j]) in subsets[str(fold)],
                            'mse':mse[k],'constant_mse':meanmse[k],'retention':1-mse[k]/meanmse[k]})
            print(json.dumps({'analyzed':fit['run']}),flush=True)
    for name,rows in [('geometry',geo_rows),('retention',error_rows),('trajectories',trajectory)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)


def summarize(out):
    contrasts = []
    keys = ['model','width','checkpoint','seed','condition']
    for kind,metrics in [('geometry',['D','norm','leverage','restricted_D','outside_fraction']),('retention',['retention'])]:
        df = pd.read_csv(out/f'{kind}.csv')
        # Geometry: mean genes within fold, then mean folds within seed.
        # Retention: mean per-gene skill within donor, then equal donor mean.
        group_unit = ['fold'] if kind=='geometry' else ['donor']
        for panel,sub in [('panel',df),('target_dominated',df[df.target_dominated])]:
            perunit = sub.groupby(keys+group_unit)[metrics].mean().reset_index()
            seed = perunit.groupby(keys)[metrics].mean().reset_index()
            for metric in metrics:
                for (model,width,checkpoint),g in seed.groupby(['model','width','checkpoint']):
                    p = g.pivot(index='seed',columns='condition',values=metric)
                    for name,a,b in [('H1','low','high'),('H2','weighted','low')]:
                        if a in p and b in p:
                            contrasts.append({'kind':kind,'panel':panel,'metric':metric,'model':model,
                                'width':int(width),'checkpoint':str(checkpoint),'contrast':name,
                                'reference_mean':float(p[b].mean()),**interval(p[a]-p[b])})
        for (model,width,checkpoint,gene),g in df.groupby(['model','width','checkpoint','gene']):
            p = g.groupby(['seed','condition'])[metrics].mean().reset_index()
            for metric in metrics:
                wide = p.pivot(index='seed',columns='condition',values=metric)
                for name,a,b in [('H1','low','high'),('H2','weighted','low')]:
                    if a in wide and b in wide:
                        contrasts.append({'kind':kind,'panel':gene,'metric':metric,'model':model,
                            'width':int(width),'checkpoint':str(checkpoint),'contrast':name,
                            'reference_mean':float(wide[b].mean()),'folds_present':sorted(g.fold.unique().tolist()),
                            **interval(wide[a]-wide[b])})
    save(out/'contrasts.json',contrasts)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',choices=['original','zero'],default='original')
    a=p.parse_args(); root=guard(a.root)
    out=root/f'amendment_v2/analysis_{a.source}'
    if (out/'SUMMARY.json').exists():
        raise RuntimeError('Analysis already complete; preserve it')
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with threadpool_limits(limits=2):
        obs,subsets=exposure(root,out)
        collect(root,a.source,out,obs,subsets)
        summarize(out)
    save(out/'SUMMARY.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-start,
        'source':a.source,'spec_sha256':digest(Path(__file__).with_name('SPEC.md')),
        'script_sha256':digest(__file__),'common_sha256':digest(Path(__file__).with_name('common.py')),
        'status_of_inference':'exploratory on previously examined donors; no original endpoints replaced'})
