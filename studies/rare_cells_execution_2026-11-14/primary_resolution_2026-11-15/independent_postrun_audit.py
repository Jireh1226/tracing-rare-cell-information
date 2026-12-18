"""Independent fixed-N audit. No producer imports, GPU operations or fitting.

Default complete mode REFUSES fresh artifacts until BOTH completion receipts
certify all360 fits/all240 readouts. self-test and pilot-fixture never open
fresh weights, readout scores or fresh analysis. Output is a JSON audit receipt.
"""
import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t
from threadpoolctl import threadpool_limits

ROOT=Path('/work/rare-cell-study')
REL='primary_resolution_2026-11-15'
LOCK_SHA='a5158777364f51a5991aa8578dbfcdf99b2abe250ce6cfeafecf7a864d29fcd7'
SEEDS=list(range(10000,10040))
CONDITIONS=['high','low','weighted']
METRICS=['H1','H2','high_expression','low_expression','high_identification','low_identification']
MAX_ERROR=0.
FORWARD_ATOL=1e-4
FORWARD_RTOL=1e-4

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())

def check(a,b,label='',atol=2e-10,rtol=2e-9):
    global MAX_ERROR
    a,b=np.asarray(a,float),np.asarray(b,float)
    np.testing.assert_allclose(a,b,atol=atol,rtol=rtol,equal_nan=True,err_msg=label)
    use=np.isfinite(a)&np.isfinite(b)
    if use.any():MAX_ERROR=max(MAX_ERROR,float(np.max(np.abs(a-b)[use])))

def completion_gate(out):
    # This function precedes ANY fresh fit/score/analysis artifact access.
    if not (out/'FITS_DONE.json').is_file() or not (out/'DONE.json').is_file():
        raise RuntimeError('REFUSED: both FITS_DONE.json and DONE.json must exist before fresh artifact audit')
    fits=read(out/'FITS_DONE.json');done=read(out/'DONE.json')
    if fits.get('status')!='complete' or done.get('status')!='complete':raise RuntimeError('REFUSED: incomplete receipt')
    if len(fits.get('fits',[]))!=360 or len(fits.get('readouts',[]))!=240:raise RuntimeError('REFUSED: incomplete fit/readout grid')
    if (done.get('fresh_seeds'),done.get('ae_fits'),done.get('readout_families'))!=(40,360,240):raise RuntimeError('REFUSED: wrong completion counts')
    keys=[(a['fold'],a['seed'],a['condition']) for a in fits['fits']]
    expected=set(itertools.product(range(3),SEEDS,CONDITIONS))
    if len(set(keys))!=360 or set(keys)!=expected:raise RuntimeError('REFUSED: wrong fit identities')
    runs=[a['run'] for a in fits['fits']];sources=[a['source_run'] for a in fits['readouts']]
    if len(set(runs))!=360 or len(set(sources))!=240:raise RuntimeError('REFUSED: duplicate receipt identities')
    if set(sources)!={a['run'] for a in fits['fits'] if a['condition']!='weighted'}:raise RuntimeError('REFUSED: wrong readout sources')
    if sha(out/'LOCK.json')!=LOCK_SHA or fits['lock_sha256']!=LOCK_SHA:raise RuntimeError('REFUSED: lock changed')
    return fits,done

def gram_geometry(W,markers):
    W=np.asarray(W,float);markers=np.asarray(markers,int)
    # Direct selected Gram rows, not producer W(WW')W shortcut.
    G=W[:,markers].T@W;diagonal=G[np.arange(len(markers)),markers]
    denominator=np.square(G).sum(1)
    D=np.divide(diagonal**2,denominator,out=np.zeros(len(markers)),where=denominator>0)
    norms=np.sqrt(np.square(W).sum(0));median=np.median(norms[norms>0]) if (norms>0).any() else 0.
    off=np.maximum(denominator-diagonal**2,0.)
    return dict(A=float(D.mean()),marker_D=D,marker_norms=norms[markers],
        marker_norm_to_median=norms[markers]/median if median>0 else np.zeros(len(markers)),
        numerically_negligible_markers=int(((norms[markers]==0)|(norms[markers]<1e-6*median)).sum()),
        marker_offdiagonal_power_fraction=np.divide(off,denominator,out=np.zeros(len(markers)),where=denominator>0))

def average_precision(y,scores):
    y=np.asarray(y,int);scores=np.asarray(scores,float)
    assert len(y)==len(scores) and set(np.unique(y))=={0,1} and np.isfinite(scores).all()
    order=np.argsort(-scores,kind='stable');s=scores[order];truth=y[order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    tp=np.cumsum(truth)[ends];increments=np.diff(np.r_[0,tp])/truth.sum()
    return float(np.sum(increments*tp/(ends+1)))

def ap_reference(y,scores,seed):
    rng=np.random.default_rng(seed)
    null=np.array([average_precision(rng.permutation(y),scores) for _ in range(100)])
    ap=average_precision(y,scores)
    return dict(AP=ap,prevalence=float(np.mean(y)),shuffle_mean_AP=float(null.mean()),
        AP_minus_shuffle=float(ap-null.mean()),shuffle_sd=float(null.std(ddof=1)),
        n=len(y),positives=int(np.sum(y)),permutation_seed=seed)

def forward_saved(features,scaler,linear,mlp):
    """NumPy inference only; preserve the original float32 feature interface."""
    scaled=((np.asarray(features,dtype=np.float32)-scaler['mean'])/scaler['std']).astype(np.float32)
    lin=np.asarray(scaled@linear['coefficient'].T+linear['intercept'],dtype=np.float32).ravel()
    hidden=np.maximum(scaled@mlp['0.weight'].T+mlp['0.bias'],0)
    neural=(hidden@mlp['2.weight'].T+mlp['2.bias']).ravel()
    assert np.isfinite(lin).all() and np.isfinite(neural).all()
    return dict(linear=lin,mlp=neural)

def replay_saved_forward(x,parts,W,folder,scores):
    # Fixed before fresh outcomes: full reserved probe, first32 validation rows,
    # and a deterministic roughly256-row stride through the test partition.
    test=parts['test'];step=max(1,len(test)//256)
    rows=np.unique(np.r_[parts['probe'],parts['validation'][:32],test[::step]])
    features=np.asarray(x[rows]@W.T,dtype=np.float32)
    prediction=forward_saved(features,np.load(folder/'scaler.npz'),np.load(folder/'linear.npz'),np.load(folder/'mlp.npz'))
    errors={}
    for family,value in prediction.items():
        reference=scores[family][rows]
        np.testing.assert_allclose(value,reference,atol=FORWARD_ATOL,rtol=FORWARD_RTOL,
            err_msg='saved parameter forward replay '+family)
        errors[family]=float(np.max(np.abs(value-reference)))
    return dict(rows=len(rows),row_indices_sha256=hashlib.sha256(rows.tobytes()).hexdigest(),errors=errors)

def original_forward_fixture(root):
    """Only original seed0 artifacts; never opens this replication's outputs."""
    old=read(root/'results/main_fits_v1/SUMMARY.json')
    rr=read(root/'results/readouts_v1/SUMMARY.json')
    lookup={r['source_run']:r for r in rr['records'] if r['source_run']!='input'}
    receipts=[]
    for fold in range(3):
        data=root/f'data/processed/fold_{fold}';x=sparse.load_npz(data/'expression_log1p.npz');parts=np.load(data/'partitions.npz')
        selected=[f for f in old['fits'] if f['fold']==fold and f['seed']==0 and f['model']=='relu' and f['width_role']=='primary' and f['condition'] in ['high','low']]
        assert len(selected)==2
        for fit in selected:
            cp=root/fit['run']/'selected.npz';assert sha(cp)==fit['selected_sha256']
            r=lookup[fit['run']];folder=root/r['readout_folder'];assert sha(folder/'scores.npz')==r['scores_sha256']
            receipts.append(dict(fold=fold,condition=fit['condition'])|replay_saved_forward(x,parts,np.load(cp)['W'],folder,np.load(folder/'scores.npz')))
    return dict(status='ORIGINAL_FORWARD_FIXTURE_PASS',original_seed=0,models=6,
        atol=FORWARD_ATOL,rtol=FORWARD_RTOL,receipts=receipts,fresh_artifacts_read=False,no_fitting_or_GPU=True)

def interval(values,level=.95):
    a=np.asarray(values,float);assert len(a)>1 and np.isfinite(a).all()
    mean=a.mean();sd=np.sqrt(np.sum((a-mean)**2)/(len(a)-1));h=t.ppf((1+level)/2,len(a)-1)*sd/np.sqrt(len(a))
    return dict(n=len(a),mean=float(mean),sd=float(sd),lower=float(mean-h),upper=float(mean+h),half_width=float(h))

def status(values,name):
    a=interval(values)
    if name=='H1':return 'supported' if a['upper']<0 else 'contradicted' if a['lower']>0 else 'unresolved'
    return 'supported' if a['lower']>0 else 'contradicted' if a['upper']<0 else 'unresolved'

def seeds_from_records(records,seeds):
    lookup={(r['fold'],r['seed'],r['condition']):r for r in records}
    assert len(lookup)==len(records)==len(seeds)*9
    assert set(lookup)==set(itertools.product(range(3),seeds,CONDITIONS))
    result=[]
    for seed in seeds:
        row=dict(seed=seed)
        for name,a,b in [('H1','low','high'),('H2','weighted','low')]:
            row[name]=sum((lookup[f,seed,a]['geometry']['A']-lookup[f,seed,b]['geometry']['A'])/3 for f in range(3))
        for condition in ['high','low']:
            values={}
            for f in range(3):
                dd=lookup[f,seed,condition]['donors'];assert not set(dd)&set(values);values.update(dd)
            assert len(values)==8
            row[condition+'_expression']=sum(d['errors']['target']['retention_score']/8 for d in values.values())
            row[condition+'_identification']=sum(d['identification']['mlp']['AP_minus_shuffle']/8 for d in values.values())
        result.append(row)
    return pd.DataFrame(result)

def check_summary(table,saved):
    for name in METRICS:
        for k,v in interval(table[name]).items():check(saved[name][k],v,'CI '+name)
        assert saved[name]['directional_status']==status(table[name],name)
        if name in ['H1','H2']:
            for k,v in interval(table[name],.975).items():check(saved[name]['familywise_sensitivity_97_5'][k],v,'sensitivity CI')
            for item in saved[name]['effect_exclusions']:
                expected=saved[name]['lower']>-item['delta'] if name=='H1' else saved[name]['upper']<item['delta']
                assert item['predicted_effect_at_least_delta_excluded']==expected
    components=[status(table[n],n) for n in ['H1','high_expression','low_expression','high_identification','low_identification']]
    joint='supported' if all(v=='supported' for v in components) else 'contradicted_component' if any(v=='contradicted' for v in components) else 'unresolved'
    assert saved['H1_joint_status']==joint

def compare_csv(path,table,keys,values):
    actual=pd.read_csv(path);assert len(actual)==len(table) and not actual.duplicated(keys).any()
    a=actual.set_index(keys).sort_index();b=table.set_index(keys).sort_index()
    assert a.index.equals(b.index);check(a[values],b[values],str(path.name))

def quotas(total,capacities):
    keys=sorted(capacities);v=np.array([capacities[k] for k in keys]);ideal=total*v/v.sum();q=np.floor(ideal).astype(int)
    for j in sorted(range(len(q)),key=lambda j:(-(ideal[j]-q[j]),keys[j]))[:total-int(q.sum())]:q[j]+=1
    return dict(zip(keys,q))

def regenerate_sample(groups,seed):
    pos={k:len(v) for k,v in groups.items() if k[1]=='cDC2'};neg={k:len(v) for k,v in groups.items() if k[1]!='cDC2'}
    hp=quotas(1000,pos);lp=quotas(100,hp);ln=quotas(19900,neg);hn=quotas(19000,ln)
    rng=np.random.default_rng(seed);draws={k:rng.permutation(groups[k]) for k in sorted(groups)}
    return {name:np.sort(np.concatenate([draws[k][:n] for k,n in (p|q).items()])) for name,p,q in [('low',lp,ln),('high',hp,hn)]}

def pilot_fixture(root):
    # Deliberately no access to REL/analysis, REL/fits or REL/readouts.
    old=read(root/'results/analysis_v1/RESULTS.json')
    records=[r for r in old['records'] if r['model']=='relu' and r['width_role']=='primary']
    table=seeds_from_records(records,list(range(5)))
    check(table.H1.mean(),.00005340838858678664);check(table.H2.mean(),-.0003365564308808997)
    check(table.H1.std(ddof=1),.0005260671980513717);check(table.H2.std(ddof=1),.0005395288245365441)
    csv=pd.read_csv(root/'results/analysis_v1/seed_summaries.csv')
    csv=csv[(csv.model=='relu')&(csv.width_role=='primary')]
    for row in table.to_dict('records'):
        for condition in ['high','low']:
            r=csv[(csv.seed==row['seed'])&(csv.condition==condition)].iloc[0]
            check(row[condition+'_expression'],r.retention_score)
            check(row[condition+'_identification'],r.AP_minus_shuffle)
    for name,a,b in [('H1','low','high'),('H2','weighted','low')]:
        lookup={(r['fold'],r['seed'],r['condition']):r for r in records}
        X=np.array([np.concatenate([np.array(lookup[f,s,a]['geometry']['marker_D'])-np.array(lookup[f,s,b]['geometry']['marker_D']) for f in range(3)]) for s in range(5)])
        check(X.mean(1),table[name]);check(np.cov(X,rowvar=False).sum()/3600,table[name].var(ddof=1))
    return dict(status='PILOT_FIXTURE_PASS',original_seeds=5,fresh_artifacts_read=False,max_absolute_discrepancy=MAX_ERROR)

def self_test():
    from sklearn.metrics import average_precision_score
    rng=np.random.default_rng(81)
    for _ in range(100):
        y=np.r_[np.ones(9,int),np.zeros(11,int)];rng.shuffle(y);scores=rng.integers(-3,4,len(y))
        check(average_precision(y,scores),average_precision_score(y,scores))
    check(gram_geometry(np.eye(3),range(3))['marker_D'],np.ones(3))
    check(gram_geometry(np.ones((1,3)),range(3))['marker_D'],np.full(3,1/3))
    check(gram_geometry(np.zeros((2,3)),range(3))['marker_D'],np.zeros(3))
    assert status([1,1.1,1,1.1,1],'H1')=='contradicted'
    assert status([-1,-1.1,-1,-1.1,-1],'H1')=='supported'
    assert status([-1,0,1,0,0],'H2')=='unresolved'
    try:completion_gate(Path('/__nonexistent_completion_gate_fixture__'))
    except RuntimeError as e:assert str(e).startswith('REFUSED:')
    else:raise AssertionError('Completion gate did not refuse')
    return dict(status='SELF_TEST_PASS',AP_tie_fixtures=100,geometry_fixtures=3,completion_gate_refusal=True,fresh_artifacts_read=False)

def complete_audit(root):
    out=root/REL;fits,done=completion_gate(out)
    lock=read(out/'LOCK.json');assert lock['seeds']==SEEDS and lock['device']=='cpu' and lock['workers']==4
    assert lock['threads_per_worker']==1 and lock['width']==8 and len(lock['sample_hashes'])==120
    hashes=lock['hashes']|lock['sample_hashes']
    for path,h in hashes.items():assert sha(root/path)==h,path
    analysis=out/'analysis';result=read(analysis/'RESULTS.json')
    assert result['status']=='complete' and sha(analysis/'RESULTS.json')==done['results_sha256']
    assert result['lock_sha256']==LOCK_SHA and result['completed_sha256']==sha(out/'FITS_DONE.json')
    assert result['original_sha256']==sha(root/'results/analysis_v1/RESULTS.json')
    assert result['script_sha256']==lock['hashes'][REL+'/analyze_replication.py']
    published={(r['fold'],r['seed'],r['condition']):r for r in result['records']};assert len(published)==len(result['records'])==360
    readouts={r['source_run']:r for r in fits['readouts']}
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    reconstructed=[];components=[];epochs=[];initial={};artifact_hashes={};AP_count=0;expression_count=0;forward_replays=[]
    for fold in range(3):
        data=root/f'data/processed/fold_{fold}';x=sparse.load_npz(data/'expression_log1p.npz')
        parts=np.load(data/'partitions.npz');meta=read(data/'manifest.json');markers=np.array(meta['panel_local']['cDC2'])
        mean=np.load(data/'training_reference_mean.npy');genes=pd.read_csv(data/'genes.csv',index_col=0)
        groups={}
        for row in parts['train']:groups.setdefault((str(donors[row]),str(labels[row])),[]).append(int(row))
        forbidden=np.r_[parts['probe'],parts['validation'],parts['test']]
        for seed in SEEDS:
            path=out/f'samples/f{fold}_s{seed}.npz';sample=np.load(path);regenerated=regenerate_sample(groups,seed+1000*fold)
            for c in ['high','low']:
                np.testing.assert_array_equal(sample[c],regenerated[c]);assert len(np.unique(sample[c]))==20000
                assert not np.isin(sample[c],forbidden).any()
            np.testing.assert_array_equal(sample['weighted'],sample['low'])
            target=labels[sample['low']]=='cDC2';check(sample['weights'],np.where(target,10.,.95/.995),atol=1e-14,rtol=0)
        for fit in sorted([a for a in fits['fits'] if a['fold']==fold],key=lambda a:(a['seed'],a['condition'])):
            seed,condition=fit['seed'],fit['condition'];path=root/fit['run'];saved=published[fold,seed,condition]
            assert fit['width']==8 and fit['width_role']=='primary' and fit['model']=='relu' and fit['steps']==16000
            config=read(path/'config.json');receipt=read(path/'result.json')
            for k,v in receipt.items():assert fit[k]==v
            assert sha(path/'config.json')==fit['config_sha256'] and sha(path/'selected.npz')==fit['selected_sha256']
            assert config['seed']==seed and config['device']=='cpu' and config['relu'] is True and config['width']==8
            assert (config['epochs'],config['lr'],config['batch'])==(400,.001,512)
            assert config['train_shape']==[20000,2000] and config['metadata']['replication_lock']==LOCK_SHA
            assert config['metadata']['sample_sha256']==lock['sample_hashes'][REL+f'/samples/f{fold}_s{seed}.npz']
            assert config['metadata']['fold']==fold and config['metadata']['condition']==condition
            for n,h in config['source_hashes'].items():assert h==lock['hashes']['scripts/'+n]
            history=[json.loads(line) for line in (path/'history.jsonl').read_text().splitlines()]
            assert len(history)==401 and [r['epoch'] for r in history]==list(range(401))
            values=np.array([r['validation_mse'] for r in history]);assert np.isfinite(values).all()
            assert np.isfinite([r['train_mse'] for r in history]).all()
            selected=int(np.argmin(values));assert selected==fit['best_epoch']
            assert values[selected]==fit['best_validation_mse'] and history[selected]['train_mse']==fit['selected_train_mse']
            cp=np.load(path/'selected.npz');W,b=cp['W'].astype(float),cp['b'].astype(float)
            assert W.shape==(8,2000) and b.shape==(2000,) and np.isfinite(W).all() and np.isfinite(b).all()
            for epoch in [0,25,50,100,200,400]:
                name=path/f'checkpoint_{epoch:04d}.npz';assert name.is_file();artifact_hashes[str(name.relative_to(root))]=sha(name)
                if epoch==0:
                    ini=np.load(name)
                    if (fold,seed) not in initial:initial[fold,seed]={k:ini[k].copy() for k in ['W','b']}
                    for k in ['W','b']:np.testing.assert_array_equal(ini[k],initial[fold,seed][k])
                if epoch==selected:
                    at=np.load(name)
                    for k in ['W','b']:np.testing.assert_array_equal(at[k],cp[k])
            for name in ['selected.npz','history.jsonl','config.json','result.json']:
                artifact_hashes[str((path/name).relative_to(root))]=sha(path/name)
            geom=gram_geometry(W,markers)
            for k,v in geom.items():check(saved['geometry'][k],v,'geometry '+k)
            record=dict(fold=fold,seed=seed,condition=condition,geometry=geom,donors={})
            epochs.append(dict(fold=fold,seed=seed,condition=condition,selected_epoch=selected,seconds=fit['seconds']))
            if condition!='weighted':
                r=readouts[fit['run']];rp=root/r['readout_folder'];assert r['selected_representation_sha256']==fit['selected_sha256']
                for name,key in [('scores.npz','scores_sha256'),('selection.json','selection_sha256')]:assert sha(rp/name)==r[key]
                choices=read(rp/'selection.json');assert choices['seed']==seed and choices['tuning_budget_per_family']==9
                configs=choices['configurations'];linear=[a for a in configs if a['family']=='linear'];mlp=[a for a in configs if a['family']=='MLP']
                assert len(configs)==18 and len(linear)==len(mlp)==9
                check([a['C'] for a in linear],np.logspace(-4,4,9))
                assert [(a['learning_rate'],a['weight_decay']) for a in mlp]==list(itertools.product([1e-4,1e-3,1e-2],[0.,1e-4,1e-2]))
                for c in mlp:
                    curve=np.array(c['validation_bce_curve']);assert len(curve)==101 and np.isfinite(curve).all()
                    assert int(curve.argmin())==c['selected_epoch'] and curve.min()==c['validation_bce']
                for name,grid in [('linear',linear),('MLP',mlp)]:
                    winner=max(grid,key=lambda a:a['validation_related_ap'])
                    assert choices[name]=={k:v for k,v in winner.items() if k!='validation_bce_curve'}
                scores=np.load(rp/'scores.npz')
                for family in ['linear','mlp']:assert scores[family].shape==(len(obs),) and np.isfinite(scores[family]).all()
                scaler=np.load(rp/'scaler.npz');features=np.asarray(x[parts['probe']]@cp['W'].T,dtype=np.float32)
                sd=features.std(0,dtype=np.float64);sd[sd<1e-6]=1
                check(scaler['mean'],features.mean(0,dtype=np.float64));check(scaler['std'],sd)
                if seed in [10000,10039]:
                    forward_replays.append(dict(fold=fold,seed=seed,condition=condition)|replay_saved_forward(x,parts,cp['W'],rp,scores))
                assert set(saved['donors'])==set(meta['test_donors'])
                for donor in meta['test_donors']:
                    rows=parts['test'][donors[parts['test']]==donor];target_rows=rows[labels[rows]=='cDC2']
                    truth=x[target_rows][:,markers].toarray().astype(float)
                    prediction=np.maximum(np.asarray(x[target_rows].astype(float)@W.T)@W[:,markers]+b[markers],0)
                    error=np.mean((prediction-truth)**2,0);baseline=np.mean((truth-mean[markers])**2,0)
                    detail=dict(n=len(target_rows),marker_mse=float(error.mean()),mean_predictor_mse=float(baseline.mean()),
                        retention_score=float(1-error.mean()/baseline.mean()),per_gene_mse=error,per_gene_mean_predictor_mse=baseline)
                    for k,v in detail.items():check(saved['donors'][donor]['errors']['target'][k],v,'raw expression '+k)
                    rel=rows[np.isin(labels[rows],['cDC2','Pre-cDC'])];y=(labels[rel]=='cDC2').astype(int)
                    identity={}
                    for family in ['linear','mlp']:
                        ap=ap_reference(y,scores[family][rel],100000+int(donor.split('BM')[-1]))
                        for k,v in ap.items():check(saved['donors'][donor]['identification'][family][k],v,'independent AP '+k)
                        identity[family]=ap;AP_count+=1
                    record['donors'][donor]=dict(errors={'target':detail},identification=identity);expression_count+=1
                for name in ['scores.npz','selection.json','scaler.npz','linear.npz','mlp.npz']:
                    artifact_hashes[str((rp/name).relative_to(root))]=sha(rp/name)
            reconstructed.append(record)
        print(json.dumps(dict(audit_completed_fold=fold,models=len(reconstructed))),file=sys.stderr,flush=True)
        lookup={(r['seed'],r['condition']):r for r in reconstructed if r['fold']==fold}
        for seed in SEEDS:
            for name,a,b in [('H1','low','high'),('H2','weighted','low')]:
                delta=lookup[seed,a]['geometry']['marker_D']-lookup[seed,b]['geometry']['marker_D']
                for j,value in enumerate(delta):components.append(dict(endpoint=name,fold=fold,seed=seed,marker_index=j,
                    gene_id=str(genes.index[markers[j]]),symbol=str(genes.iloc[markers[j]].gene_symbols),difference=value,contribution=value/60))
    fresh=seeds_from_records(reconstructed,SEEDS)
    old_records=[r for r in read(root/'results/analysis_v1/RESULTS.json')['records'] if r['width_role']=='primary' and r['model']=='relu']
    old=seeds_from_records(old_records,list(range(5)));pooled=pd.concat([old,fresh],ignore_index=True)
    assert set(old.seed).isdisjoint(fresh.seed) and len(pooled)==45
    for table,name,group in [(fresh,'fresh','fresh_primary'),(old,'original','original_separate'),(pooled,'pooled_secondary','pooled_secondary')]:
        compare_csv(analysis/(name+'_seed_contrasts.csv'),table,['seed'],METRICS);check_summary(table,result[group])
    comp=pd.DataFrame(components);assert len(comp)==4800
    compare_csv(analysis/'marker_contributions.csv',comp,['endpoint','fold','seed','marker_index','gene_id','symbol'],['difference','contribution'])
    compare_csv(analysis/'selected_epochs.csv',pd.DataFrame(epochs),['fold','seed','condition'],['selected_epoch','seconds'])
    folds=comp.groupby(['endpoint','seed','fold'],as_index=False).difference.mean()
    compare_csv(analysis/'fold_contrasts.csv',folds,['endpoint','seed','fold'],['difference'])
    summary=comp.groupby(['endpoint','fold','marker_index','gene_id','symbol']).difference.agg(['mean','std']).reset_index()
    compare_csv(analysis/'marker_summary_descriptive.csv',summary,['endpoint','fold','marker_index','gene_id','symbol'],['mean','std'])
    for name in ['H1','H2']:
        wide=comp[comp.endpoint==name].pivot(index='seed',columns=['fold','marker_index'],values='difference').reindex(SEEDS)
        X=wide.to_numpy();centered=X-X.mean(0);cov=centered.T@centered/39
        check(np.load(analysis/f'{name}_seed_by_fold_marker.npy'),X)
        check(np.load(analysis/f'{name}_marker_covariance_descriptive.npy'),cov,atol=1e-16)
        check(X.mean(1),fresh[name]);check(cov.sum()/3600,fresh[name].var(ddof=1),atol=1e-20,rtol=1e-10)
        mu=X.mean(0);saved=result['descriptive_accounting'][name]
        for key,value in dict(positive_component_sum=np.maximum(mu,0).sum()/60,negative_component_sum=np.minimum(mu,0).sum()/60,
            positive_fold_marker_means=(mu>0).sum(),negative_fold_marker_means=(mu<0).sum(),
            variance_from_covariance=cov.sum()/3600,fold_means=X.reshape(40,3,20).mean((0,2))).items():check(saved[key],value)
    for path,h in hashes.items():assert sha(root/path)==h,path
    for path,h in artifact_hashes.items():assert sha(root/path)==h,path
    assert len(forward_replays)==12
    return dict(status='PASS',lock_sha256=LOCK_SHA,fit_count=360,readout_families=240,fresh_seeds=40,
        original_seeds_separate=5,pooled_secondary_seeds=45,regenerated_sample_manifests=120,
        selected_histories_checked=360,paired_initializations=120,raw_expression_donor_records=expression_count,
        AP_with_100_exact_permutations_replayed=AP_count,marker_contribution_rows=4800,
        saved_parameter_forward_replays=forward_replays,forward_atol=FORWARD_ATOL,forward_rtol=FORWARD_RTOL,
        max_forward_absolute_discrepancy={family:max(r['errors'][family] for r in forward_replays) for family in ['linear','mlp']},
        artifact_hashes_checked=len(artifact_hashes),artifact_manifest_digest=hashlib.sha256(json.dumps(artifact_hashes,sort_keys=True).encode()).hexdigest(),
        max_absolute_discrepancy=MAX_ERROR,no_training_or_GPU_or_predictive_fits=True,
        scope='Conditional on fixed eight donors/panels/preprocessing; fresh-only primary inference; original five pilot only, pooled45 secondary. No outcome-based extension.',
        limitations='No optimizer trajectory replay; original fitter does not save optimizer states. No duplicate expensive off-diagonal marker interventions.',
        endpoints={k:interval(fresh[k]) for k in METRICS})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--mode',choices=['complete','self-test','pilot-fixture','forward-fixture'],default='complete')
    args=parser.parse_args()
    auditor_path=Path(__file__).resolve()
    assert auditor_path.is_file(),'Run the auditor from its saved file, not stdin, so its own source can be hashed'
    auditor_sha=sha(auditor_path);started_utc=datetime.now(timezone.utc).isoformat()
    with threadpool_limits(limits=1):
        answer=self_test() if args.mode=='self-test' else pilot_fixture(ROOT) if args.mode=='pilot-fixture' else original_forward_fixture(ROOT) if args.mode=='forward-fixture' else complete_audit(ROOT)
    assert sha(auditor_path)==auditor_sha,'Auditor source changed during execution'
    answer.update(auditor_sha256=auditor_sha,auditor_source=str(auditor_path),
        audit_started_utc=started_utc,audit_completed_utc=datetime.now(timezone.utc).isoformat())
    print(json.dumps(answer,indent=2))
