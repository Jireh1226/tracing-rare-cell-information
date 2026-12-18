"""Analyze only the completed fixed-size replication. Original rules unchanged."""
import json
import sys
from pathlib import Path

ROOT = Path('/work/rare-cell-study')
OUT = ROOT/'primary_resolution_2026-11-15'
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t
from threadpoolctl import threadpool_limits
from build_raw_cache import save_json, sha256
from study_core import dimensionality
from evaluate_main import marker_evaluation
from readouts import ap_with_null


def ci(values,level=.95):
    x = np.asarray(values,dtype=float)
    assert len(x)>1 and np.isfinite(x).all()
    sd = x.std(ddof=1)
    half = t.ppf((1+level)/2,len(x)-1)*sd/np.sqrt(len(x))
    return dict(n=len(x),mean=float(x.mean()),sd=float(sd),lower=float(x.mean()-half),
                upper=float(x.mean()+half),half_width=float(half))


def direction(result,sign):
    if sign==1:
        return 'supported' if result['lower']>0 else 'contradicted' if result['upper']<0 else 'unresolved'
    return 'supported' if result['upper']<0 else 'contradicted' if result['lower']>0 else 'unresolved'


def seed_values(records,seeds):
    lookup = {(r['fold'],r['seed'],r['condition']):r for r in records}
    expected = {(f,s,c) for f in range(3) for s in seeds for c in ['high','low','weighted']}
    assert len(records)==len(lookup) and set(lookup)==expected
    rows = []
    for seed in seeds:
        row = dict(seed=seed)
        for label, a, b in [('H1','low','high'),('H2','weighted','low')]:
            row[label] = float(np.mean([lookup[f,seed,a]['geometry']['A']-
                                         lookup[f,seed,b]['geometry']['A'] for f in range(3)]))
        for condition in ['high','low']:
            donor_names = [name for f in range(3) for name in lookup[f,seed,condition]['donors']]
            assert len(donor_names)==len(set(donor_names))==8
            donors = [value for f in range(3) for value in lookup[f,seed,condition]['donors'].values()]
            assert len(donors)==8
            row[f'{condition}_expression'] = float(np.mean([d['errors']['target']['retention_score'] for d in donors]))
            row[f'{condition}_identification'] = float(np.mean([d['identification']['mlp']['AP_minus_shuffle'] for d in donors]))
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(table):
    result = {name:ci(table[name]) for name in table.columns if name!='seed'}
    for name,value in result.items():
        value['directional_status'] = direction(value,-1 if name=='H1' else 1)
    result['H1_joint_status'] = ('supported' if all(result[name]['directional_status']=='supported'
        for name in ['H1','high_expression','low_expression','high_identification','low_identification'])
        else 'contradicted_component' if any(result[name]['directional_status']=='contradicted'
        for name in ['H1','high_expression','low_expression','high_identification','low_identification'])
        else 'unresolved')
    for name in ['H1','H2']:
        result[name]['familywise_sensitivity_97_5'] = ci(table[name],.975)
        result[name]['effect_exclusions'] = [dict(delta=delta,
            predicted_effect_at_least_delta_excluded=bool(result[name]['lower']>-delta if name=='H1' else result[name]['upper']<delta))
            for delta in [.00005,.0001,.0002,.00025,.0005,.001,.002]]
    return result


def main():
    assert Path.cwd().resolve()==ROOT
    limiter = threadpool_limits(limits=1)
    lock = json.loads((OUT/'LOCK.json').read_text())
    completed = json.loads((OUT/'FITS_DONE.json').read_text())
    assert completed['status']=='complete' and len(completed['fits'])==360 and len(completed['readouts'])==240
    fit_keys = [(r['fold'],r['seed'],r['condition']) for r in completed['fits']]
    expected = {(f,s,c) for f in range(3) for s in lock['seeds'] for c in ['high','low','weighted']}
    assert len(set(fit_keys))==360 and set(fit_keys)==expected
    fit_runs = {r['run'] for r in completed['fits']}
    assert len(fit_runs)==360
    readout_sources = [r['source_run'] for r in completed['readouts']]
    assert len(set(readout_sources))==240
    assert set(readout_sources)=={r['run'] for r in completed['fits'] if r['condition'] in ['high','low']}
    assert completed['lock_sha256']==sha256(OUT/'LOCK.json')
    for name,digest in {**lock['hashes'],**lock['sample_hashes']}.items():
        assert sha256(ROOT/name)==digest,name
    obs = pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors = obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    target = labels=='cDC2'
    related = np.isin(labels,['cDC2','Pre-cDC'])
    lookup = {r['source_run']:r for r in completed['readouts']}
    destination = OUT/'analysis'
    destination.mkdir(exist_ok=True)
    records = []
    components = []
    epochs = []
    for fold in range(3):
        data = ROOT/f'data/processed/fold_{fold}'
        matrix = sparse.load_npz(data/'expression_log1p.npz')
        parts = np.load(data/'partitions.npz')
        metadata = json.loads((data/'manifest.json').read_text())
        mean = np.load(data/'training_reference_mean.npy')
        markers = np.array(metadata['panel_local']['cDC2'])
        refs = np.array(metadata['panel_local']['Pre-cDC'])
        genes = pd.read_csv(data/'genes.csv',index_col=0)
        for fit in sorted([r for r in completed['fits'] if r['fold']==fold],key=lambda r:(r['seed'],r['condition'])):
            source = ROOT/fit['run']/'selected.npz'
            assert sha256(source)==fit['selected_sha256']
            saved = np.load(source)
            W,b = saved['W'].astype(float),saved['b'].astype(float)
            D,norms = dimensionality(W)
            history = [json.loads(line) for line in (ROOT/fit['run']/'history.jsonl').read_text().splitlines()]
            assert len(history)==401 and [r['epoch'] for r in history]==list(range(401))
            best = min(range(401),key=lambda k:history[k]['validation_mse'])
            assert best==fit['best_epoch']
            assert history[best]['validation_mse']==fit['best_validation_mse']
            assert history[best]['train_mse']==fit['selected_train_mse']
            config = json.loads((ROOT/fit['run']/'config.json').read_text())
            assert config['device']=='cpu' and config['seed']==fit['seed'] and config['epochs']==400
            assert config['metadata']['replication_lock']==completed['lock_sha256']
            assert sha256(ROOT/fit['run']/'config.json')==fit['config_sha256']
            median = float(np.median(norms[norms>0])) if (norms>0).any() else 0.
            gram = W[:,markers].T@W
            diagonal = (W[:,markers]**2).sum(0)
            off = np.maximum((gram**2).sum(1)-diagonal**2,0)
            record = {k:fit[k] for k in ['fold','seed','condition','model','width','width_role','run']}
            record['geometry'] = dict(A=float(D[markers].mean()),marker_D=D[markers].tolist(),
                marker_norms=norms[markers].tolist(),
                marker_norm_to_median=np.divide(norms[markers],median,out=np.zeros(len(markers)),where=median>0).tolist(),
                numerically_negligible_markers=int(((norms[markers]==0)|(norms[markers]<1e-6*median)).sum()),
                marker_offdiagonal_power_fraction=np.divide(off,off+diagonal**2,
                    out=np.zeros(len(markers)),where=off+diagonal**2>0).tolist())
            record['donors'] = {}
            epochs.append(dict(fold=fold,seed=fit['seed'],condition=fit['condition'],
                               selected_epoch=fit['best_epoch'],seconds=fit['seconds']))
            if fit['condition'] in ['high','low']:
                rr = lookup[fit['run']]
                score_path = ROOT/rr['readout_folder']/'scores.npz'
                assert sha256(score_path)==rr['scores_sha256']
                scores = np.load(score_path)
                for donor in metadata['test_donors']:
                    rows = parts['test'][donors[parts['test']]==donor]
                    rel = rows[related[rows]]
                    detail = marker_evaluation(matrix[rows].astype(float),W,b,markers,refs,mean,labels[rows],True)
                    detail['identification'] = {family:ap_with_null(target[rel],scores[family][rel],
                        100000+int(donor.split('BM')[-1])) for family in ['linear','mlp']}
                    record['donors'][donor]=detail
            save_json(destination/f'{Path(fit["run"]).name}.json',record)
            records.append(record)
        indexed = {(r['seed'],r['condition']):r for r in records if r['fold']==fold}
        for seed in lock['seeds']:
            for name,a,b in [('H1','low','high'),('H2','weighted','low')]:
                values = np.array(indexed[seed,a]['geometry']['marker_D'])-np.array(indexed[seed,b]['geometry']['marker_D'])
                for j,value in enumerate(values):
                    components.append(dict(endpoint=name,fold=fold,seed=seed,marker_index=j,
                        gene_id=str(genes.index[markers[j]]),symbol=str(genes.iloc[markers[j]].gene_symbols),
                        difference=float(value),contribution=float(value/60)))
        print(json.dumps(dict(scored_fold=fold,records=len(records))),flush=True)
    fresh = seed_values(records,lock['seeds'])
    old_source = ROOT/'results/analysis_v1/RESULTS.json'
    old_records = [r for r in json.loads(old_source.read_text())['records'] if r['width_role']=='primary' and r['model']=='relu']
    old = seed_values(old_records,list(range(5)))
    pooled = pd.concat([old,fresh],ignore_index=True)
    fresh.to_csv(destination/'fresh_seed_contrasts.csv',index=False)
    old.to_csv(destination/'original_seed_contrasts.csv',index=False)
    pooled.to_csv(destination/'pooled_secondary_seed_contrasts.csv',index=False)
    comp = pd.DataFrame(components)
    comp.to_csv(destination/'marker_contributions.csv',index=False)
    pd.DataFrame(epochs).to_csv(destination/'selected_epochs.csv',index=False)
    component_summary = comp.groupby(['endpoint','fold','marker_index','gene_id','symbol']).difference.agg(['mean','std']).reset_index()
    component_summary.to_csv(destination/'marker_summary_descriptive.csv',index=False)
    fold_contrasts = comp.groupby(['endpoint','seed','fold']).difference.mean().reset_index()
    fold_contrasts.to_csv(destination/'fold_contrasts.csv',index=False)
    accounting = {}
    for name in ['H1','H2']:
        wide = comp[comp.endpoint==name].pivot(index='seed',columns=['fold','marker_index'],values='difference')
        assert wide.shape==(40,60) and wide.notna().all().all()
        X = wide.to_numpy()
        np.testing.assert_allclose(X.mean(1),fresh.set_index('seed').loc[wide.index,name],atol=1e-15,rtol=0)
        cov = np.cov(X,rowvar=False,ddof=1)
        np.testing.assert_allclose(cov.sum()/60**2,fresh[name].var(ddof=1),atol=1e-20,rtol=1e-10)
        means = X.mean(0)
        accounting[name] = dict(positive_component_sum=float(means.clip(min=0).sum()/60),
            negative_component_sum=float(means.clip(max=0).sum()/60),
            positive_fold_marker_means=int((means>0).sum()),negative_fold_marker_means=int((means<0).sum()),
            variance_from_covariance=float(cov.sum()/60**2),
            fold_means=fold_contrasts[fold_contrasts.endpoint==name].groupby('fold').difference.mean().tolist())
        np.save(destination/f'{name}_seed_by_fold_marker.npy',X)
        np.save(destination/f'{name}_marker_covariance_descriptive.npy',cov)
    result = dict(status='complete',fresh_primary=summarize(fresh),original_separate=summarize(old),
        pooled_secondary=summarize(pooled),lock_sha256=sha256(OUT/'LOCK.json'),
        completed_sha256=sha256(OUT/'FITS_DONE.json'),original_sha256=sha256(old_source),
        script_sha256=sha256(__file__),records=records,descriptive_accounting=accounting,
        scope='Conditional algorithm/sampling replication, fixed eight-donor cohort; no biological equivalence claim')
    save_json(destination/'RESULTS.json',result)
    lines = ['# Fixed 40-seed replication','',
        '| Endpoint | Estimate | 95% interval | Original directional rule |',
        '|---|---:|---|---|']
    for name,value in result['fresh_primary'].items():
        if isinstance(value,dict):
            lines.append(f'| {name} | {value["mean"]:.8f} | [{value["lower"]:.8f}, {value["upper"]:.8f}] | {value["directional_status"]} |')
    lines += ['',f'H1 joint assessment: {result["fresh_primary"]["H1_joint_status"]}.',
        '', 'The original five seeds were used for planning and are reported separately. The pooled 45-seed result is secondary.',
        'These intervals measure training/sampling randomness on the fixed cohort. They do not add biological donors.',
        'An interval crossing zero remains unresolved; an opposite-sign interval contradicts the specified directional component.',
        'The effect-exclusion grid in RESULTS.json quantifies compatible effects without asserting equivalence.']
    (destination/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    # Compact exact-contrast figure. Each point is one paired seed, not a donor.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for ax,name in zip(axes,['H1','H2']):
        x=fresh[name].to_numpy()
        ax.scatter(np.arange(len(x)),x,s=12,color='#28628a')
        value=result['fresh_primary'][name]
        ax.axhline(0,color='black',linewidth=.8)
        ax.axhline(value['mean'],color='#a34826')
        ax.axhspan(value['lower'],value['upper'],color='#a34826',alpha=.16)
        ax.set(title=name,xlabel='Fresh paired seed',ylabel='Panel A contrast')
    fig.savefig(destination/'fresh_seed_contrasts.png',dpi=180)
    plt.close(fig)
    save_json(OUT/'DONE.json',dict(status='complete',results_sha256=sha256(destination/'RESULTS.json'),
                                 fresh_seeds=40,ae_fits=360,readout_families=240))
    print(json.dumps({k:v for k,v in result.items() if k not in ['records']}),flush=True)


if __name__=='__main__':
    main()
