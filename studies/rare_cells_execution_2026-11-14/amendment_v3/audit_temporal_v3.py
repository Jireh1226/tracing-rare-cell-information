"""Verify completed duration results against saved trajectories and donor rows.

Run only after POSTPROCESS_STATUS_v2 declares analysis complete. No refitting,
checkpoint selection, new endpoint or modification of prior results.
"""
import argparse
import json
from itertools import product
from pathlib import Path
import random
import sys

import numpy as np
import pandas as pd
from scipy.stats import t
import torch
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'amendment_v2'))
from common import digest, guard, now, save


def check_interval(record, values):
    values = np.asarray(values, dtype=float)
    assert values.shape == (5,) and np.isfinite(values).all()
    half = t.ppf(.975, 4)*values.std(ddof=1)/np.sqrt(5)
    np.testing.assert_allclose(record['seeds'], values, atol=1e-11, rtol=1e-9)
    np.testing.assert_allclose([record['mean'], record['low'], record['high']],
        [values.mean(), values.mean()-half, values.mean()+half], atol=1e-11, rtol=1e-9)


def check_contrasts(summary, scores, geometry):
    count = 0
    for category in ['conditional_contrasts', 'conditional_changes', 'persistence',
                     'geometry_contrasts', 'geometry_changes']:
        for r in summary[category]:
            if category.startswith('geometry'):
                rows = geometry[geometry.gene == r['gene']]
                metric = 'D'
            else:
                rows = scores[(scores.gene == r['gene']) &
                    (scores.decoder == r['decoder']) & (scores.subset == r['subset'])]
                metric = r.get('metric', 'variation_skill')
            p = rows.pivot(index='seed', columns=['condition', 'epoch'], values=metric).sort_index()
            a, b = r['contrast'].split(' minus ')
            delta = lambda e: p[a, e]-p[b, e]
            if category == 'persistence':
                values = delta(1600)-.75*delta(400)
                assert r['positive_reference_eligible'] == bool(delta(400).mean()>0)
                np.testing.assert_allclose(r['reference_mean'], delta(400).mean())
            elif category.endswith('changes'):
                values = delta(r['to_epoch'])-delta(r['from_epoch'])
            else:
                values = delta(r['epoch'])
            check_interval(r, values)
            count += 1
    return count


def check_coverage(summary, scores, geometry):
    contexts=list(scores[['decoder','subset','gene']].drop_duplicates().itertuples(index=False,name=None))
    metrics=['mse','skill','variation_skill','variation_gain','bias_gain']
    contrasts=['low minus zero','weighted minus low','low minus high']
    specifications={
        'conditional_contrasts':(['decoder','subset','gene','metric','contrast','epoch'],
            {c+(m,d,e) for c,m,d,e in product(contexts,metrics,contrasts,[400,800,1600])}),
        'conditional_changes':(['decoder','subset','gene','metric','contrast','from_epoch','to_epoch'],
            {c+(m,d,e,1600) for c,m,d,e in product(contexts,metrics,contrasts,[400,800])}),
        'persistence':(['decoder','subset','gene','contrast'],
            {c+(d,) for c,d in product(contexts,contrasts[:2])}),
        'geometry_contrasts':(['gene','contrast','epoch'],
            set(product(geometry.gene.unique(),contrasts[1:],[400,800,1600]))),
        'geometry_changes':(['gene','contrast','from_epoch','to_epoch'],
            {(g,d,e,1600) for g,d,e in product(geometry.gene.unique(),contrasts[1:],[400,800])})}
    for category,(keys,expected) in specifications.items():
        actual=[tuple(row[k] for k in keys) for row in summary[category]]
        assert len(actual)==len(set(actual)),category+' duplicates'
        assert set(actual)==expected,category+' missing or unexpected records'
    return {name:len(spec[1]) for name,spec in specifications.items()}


def check_component_join(components,raw):
    join_keys=['fold','seed','epoch','model','condition','donor','gene','decoder']
    joined=components.merge(raw[raw.subset=='all_target'],on=join_keys,how='outer',
        validate='one_to_one',indicator=True,suffixes=('_component','_prediction'))
    assert (joined['_merge']=='both').all() and len(joined)==len(components)
    np.testing.assert_allclose(joined.variation_gain_component,joined.variation_gain_prediction,
        atol=1e-10,rtol=1e-9)
    np.testing.assert_allclose(joined.variation_gain_normalized,joined.variation_skill,
        atol=1e-10,rtol=1e-9)
    np.testing.assert_allclose(joined.reference_mse,joined.mean_mse,atol=1e-10,rtol=1e-9)
    return len(joined)


def verify(root):
    folder = HERE/'temporal'; out = folder/'analysis_v2'
    status = json.loads((folder/'POSTPROCESS_STATUS_v2.json').read_text())
    assert status['status'] == 'analysis complete; scientific review required'
    meta = json.loads((folder/'SUMMARY.json').read_text())
    expected = {(f,s,c) for f in range(3) for s in range(5)
                for c in ['zero','low','high','weighted']}
    assert meta['status'] == 'complete' and not meta['failures']
    assert len(meta['fits']) == 60
    assert {(r['fold'],r['seed'],r['condition']) for r in meta['fits']} == expected
    checks = {}
    training_manifest=json.loads((folder/'PRE_RUN_MANIFEST.json').read_text())
    training_sources={'TEMPORAL_SPEC.md':HERE/'TEMPORAL_SPEC.md',
                      'extend_training.py':HERE/'extend_training.py',
                      'train_ae.py':root/'scripts/train_ae.py',
                      'study_core.py':root/'scripts/study_core.py'}
    assert set(training_manifest['sources']) == set(training_sources)
    for name, expected_hash in training_manifest['sources'].items():
        assert digest(training_sources[name]) == expected_hash
    original_lock=json.loads((root/'manifests/gpu1_recovery_source_lock.json').read_text())
    for path, expected_hash in original_lock.items(): assert digest(root/path)==expected_hash
    original_models=json.loads((root/'results/main_fits_v1/SUMMARY.json').read_text())['fits']
    for r in original_models: assert digest(root/r['run']/'selected.npz')==r['selected_sha256']
    raw_lock=json.loads((root/'manifests/raw_cache.json').read_text())
    for key,name in [('counts_sha256','hca_counts.npz'),('obs_sha256','hca_observations.csv.gz'),
                     ('genes_sha256','gene_metadata.csv.gz')]:
        assert digest(root/'data/raw'/name)==raw_lock[key]
    checks['preserved_original_sources_models_raw_inputs']=[len(original_lock),len(original_models),3]
    checks['extension_training_source_hashes']=len(training_sources)
    for fit in meta['fits']:
        run = root/fit['run']; cfg = json.loads((run/'config.json').read_text())
        original = root/cfg['original']
        for epoch in [0,25,50,100,200,400,800,1200,1600]:
            assert (run/f'training_state_{epoch:04d}.pt').stat().st_size>0
        new = [json.loads(r) for r in (run/'history.jsonl').read_text().splitlines()]
        old = [json.loads(r) for r in (original/'history.jsonl').read_text().splitlines()]
        assert len(new) == 1601 and len(old) == 401
        assert [r['epoch'] for r in new] == list(range(1601))
        for r, before in zip(new, old):
            for k in ['train_mse','validation_mse','last_batch_gradient_norm']:
                assert r[k] == before[k]
        for epoch in [0,25,50,100,200,400]:
            a = np.load(run/f'checkpoint_{epoch:04d}.npz')
            b = np.load(original/f'checkpoint_{epoch:04d}.npz')
            for k in ['W','b']: np.testing.assert_array_equal(a[k], b[k])
        for epoch in [800,1600]:
            checkpoint = np.load(run/f'checkpoint_{epoch:04d}.npz')
            # These trusted files were generated by this study, not downloaded.
            state = torch.load(run/f'training_state_{epoch:04d}.pt', map_location='cpu', weights_only=False)
            assert state['epoch'] == epoch
            for k in ['W','b']:
                assert np.isfinite(checkpoint[k]).all()
                np.testing.assert_array_equal(checkpoint[k], state['model'][k].numpy())
            assert len(state['optimizer']['state']) == 2
            groups=state['optimizer']['param_groups'];assert len(groups)==1
            group=groups[0];assert group['lr']==.001 and group['weight_decay']==0
            assert tuple(group['betas'])==(.9,.999) and group['eps']==1e-8
            assert not group['amsgrad'] and len(group['params'])==2
            for parameter,name in zip(group['params'],['W','b']):
                item=state['optimizer']['state'][parameter]
                assert item['step'].item() == epoch*40
                for key in ['exp_avg','exp_avg_sq']:
                    assert item[key].shape==state['model'][name].shape
                    assert torch.isfinite(item[key]).all()
                assert (item['exp_avg_sq']>=0).all()
            assert all(k in state for k in ['torch_rng','numpy_rng','python_rng','minibatch_rng'])
            torch.Generator(device='cpu').set_state(state['torch_rng'])
            np.random.RandomState().set_state(state['numpy_rng'])
            random.Random().setstate(state['python_rng'])
            rng=np.random.default_rng();rng.bit_generator.state=state['minibatch_rng']
    checks['exact_prefix_and_complete_trajectory_audits'] = 60
    checks['endpoint_model_optimizer_rng_structural_audits'] = 120
    checks['declared_training_state_file_inventory'] = 540
    for name, field in [('postprocess_job_v2.json','hashes')]:
        receipt = json.loads((folder/name).read_text())
        for path, expected_hash in receipt[field].items():
            assert digest(root/path) == expected_hash, path
        checks['queued_sources_inputs'] = len(receipt[field])
    manifest = json.loads((out/'INPUT_MANIFEST.json').read_text())
    for category in ['input_hashes','dependencies']:
        for path, expected_hash in manifest[category].items():
            assert digest(root/path) == expected_hash, path
    audits = json.loads((out/'fit_audit.json').read_text())
    assert len(audits) == 120
    assert {(r['fold'],r['seed'],r['condition'],r['epoch']) for r in audits} == {
        (f,s,c,e) for f,s,c in expected for e in [800,1600]}
    for a in audits:
        run = folder/f"f{a['fold']}_s{a['seed']}_{a['condition']}"
        cf = out/'coefficients'/f"f{a['fold']}_s{a['seed']}_{a['condition']}_e{a['epoch']}.npz"
        assert digest(run/f"checkpoint_{a['epoch']:04d}.npz") == a['checkpoint_sha256']
        assert digest(cf) == a['coefficient_sha256']
    checks['analyzed_checkpoint_coefficient_pairs'] = len(audits)

    raw = pd.read_csv(out/'conditional.csv')
    row_keys=['fold','seed','epoch','condition','model','decoder','subset','donor','gene']
    assert not raw.duplicated(row_keys).any()
    baseline_path=HERE/'summary/conditional_donor_means.csv'
    baseline=pd.read_csv(baseline_path)
    baseline=baseline[(baseline.epoch==400)&(baseline.model=='relu')&(baseline.gene!='PANEL')]
    stable_keys=['seed','condition','model','decoder','subset','donor','gene']
    expected_rows=set(baseline[stable_keys].itertuples(index=False,name=None))
    assert len(expected_rows)==len(baseline)
    for endpoint in [800,1600]:
        new=raw[raw.epoch==endpoint]
        assert len(new)==len(expected_rows)
        assert set(new[stable_keys].itertuples(index=False,name=None))==expected_rows
    checks['donor_row_coverage_source_sha256']=digest(baseline_path)
    assert np.isfinite(raw.mean_mse).all() and (raw.mean_mse>0).all()
    np.testing.assert_allclose(raw.skill,1-raw.mse/raw.mean_mse,atol=1e-11)
    np.testing.assert_allclose(raw.variation_skill,
        (2*raw.covariance-raw.prediction_variance)/raw.mean_mse,atol=1e-11)
    np.testing.assert_allclose(raw.mse, raw.bias_squared+raw.truth_variance+
        raw.prediction_variance-2*raw.covariance, atol=1e-10)
    np.testing.assert_allclose(raw.mean_mse-raw.mse, raw.variation_gain+raw.bias_gain, atol=1e-10)
    keys = ['seed','epoch','model','condition','decoder','subset']
    metrics = ['mse','skill','variation_skill','variation_gain','bias_gain']
    panel = raw.groupby(keys+['donor'], as_index=False)[metrics].mean(); panel['gene']='PANEL'
    pooled = pd.concat([raw[keys+['donor','gene']+metrics], panel], ignore_index=True)
    rebuilt = pooled.groupby(keys+['gene'])[metrics].mean().sort_index()
    scores = pd.read_csv(out/'seed_scores.csv')
    original_scores=pd.read_csv(HERE/'summary/conditional_seed_means.csv')
    original_scores=original_scores[(original_scores.model=='relu')&(original_scores.epoch==400)]
    source400=original_scores.set_index(keys+['gene']).sort_index()
    saved400=scores[scores.epoch==400].set_index(keys+['gene']).sort_index()
    assert source400.index.equals(saved400.index)
    np.testing.assert_allclose(source400[metrics],saved400[metrics],atol=1e-12)
    saved = scores[scores.epoch.isin([800,1600])].set_index(keys+['gene']).sort_index()
    assert rebuilt.index.equals(saved.index)
    np.testing.assert_allclose(rebuilt[metrics], saved[metrics], atol=1e-11, rtol=1e-9)
    checks['donor_aggregated_duration_rows'] = len(rebuilt)

    geometry = pd.read_csv(out/'geometry_seed_means.csv')
    old_geometry=[]
    for source in ['original','zero']:
        g=pd.read_csv(root/f'amendment_v2/analysis_{source}/geometry.csv')
        old_geometry.append(g[(g.width==8)&(g.model=='relu')&(g.checkpoint.astype(str)=='400')])
    old_geometry=pd.concat(old_geometry)
    gp400=old_geometry.groupby(['seed','epoch','condition'],as_index=False).D.mean();gp400['gene']='PANEL'
    gg400=old_geometry.groupby(['seed','epoch','condition','gene'],as_index=False).D.mean()
    source400geometry=pd.concat([gp400,gg400]).set_index(['seed','epoch','condition','gene']).sort_index()
    saved400geometry=geometry[geometry.epoch==400].set_index(['seed','epoch','condition','gene']).sort_index()
    assert source400geometry.index.equals(saved400geometry.index)
    np.testing.assert_allclose(source400geometry.D,saved400geometry.D,atol=1e-12)
    new_geometry=pd.read_csv(out/'geometry.csv')
    gp=new_geometry.groupby(['seed','epoch','condition'],as_index=False).D.mean();gp['gene']='PANEL'
    gg=new_geometry.groupby(['seed','epoch','condition','gene'],as_index=False).D.mean()
    rebuilt_geometry=pd.concat([gp,gg]).set_index(['seed','epoch','condition','gene']).sort_index()
    saved_geometry=geometry[geometry.epoch.isin([800,1200,1600])].set_index(
        ['seed','epoch','condition','gene']).sort_index()
    assert rebuilt_geometry.index.equals(saved_geometry.index)
    np.testing.assert_allclose(rebuilt_geometry.D,saved_geometry.D,atol=1e-12)
    checks['fold_aggregated_geometry_rows']=len(rebuilt_geometry)
    summary = json.loads((out/'SUMMARY.json').read_text())
    assert summary['script_sha256'] == digest(HERE/'temporal_analysis_v2.py')
    assert summary['spec_sha256'] == digest(HERE/'TEMPORAL_SPEC.md')
    checks['summary_record_coverage']=check_coverage(summary,scores,geometry)
    checks['paired_endpoint_change_and_retention_intervals'] = check_contrasts(summary, scores, geometry)
    components = pd.read_csv(HERE/'expression_components_temporal/donor_components.csv')
    for suffix in ['', '_normalized']:
        np.testing.assert_allclose(components['variation_gain'+suffix],
            components['amplitude'+suffix]+components['zero_penalty'+suffix]+components['separation'+suffix],
            atol=1e-11, rtol=1e-9)
    checks['duration_expression_component_rows'] = len(components)
    # The component pipeline independently rebuilds predictions. Internal
    # identities alone would not detect a wrong checkpoint or decoder there.
    checks['independent_prediction_component_join_rows']=check_component_join(components,raw)
    component_manifest=json.loads((HERE/'expression_components_temporal/SUMMARY.json').read_text())
    for path,expected_hash in component_manifest['input_hashes'].items():
        assert digest(root/path)==expected_hash
    checks['duration_component_input_hashes']=len(component_manifest['input_hashes'])
    return checks


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--root', type=Path, required=True)
    root=guard(parser.parse_args().root)
    output=HERE/'temporal/INDEPENDENT_AUDIT.json'
    if output.exists(): raise RuntimeError('Preserve prior audit result')
    try:
        with threadpool_limits(limits=1): checks=verify(root)
    except Exception as error:
        save(output, dict(status='failed', utc=now(), error=repr(error), script_sha256=digest(__file__)))
        raise
    save(output, dict(status='passed', utc=now(), checks=checks, script_sha256=digest(__file__),
        scope='Duration evidence audit. Scientific interpretation and goal completion require separate review.'))
    print(json.dumps(checks))
