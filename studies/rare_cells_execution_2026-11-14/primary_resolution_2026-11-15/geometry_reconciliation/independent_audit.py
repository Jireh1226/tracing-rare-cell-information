"""Post-completion, one-thread independent raw-weight geometry audit. No producer imports."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from threadpoolctl import threadpool_limits


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def run(root):
    started = datetime.now(timezone.utc).isoformat()
    source_sha = sha(__file__)
    base = root/'primary_resolution_2026-11-15'
    dest = base/'geometry_reconciliation'
    done = read(dest/'DONE.json')
    assert done['status'] == 'complete'
    assert sha(dest/'RESULTS.json') == done['results_sha256']
    answer = read(dest/'RESULTS.json')
    fits = read(base/'FITS_DONE.json')
    primary_done = read(base/'DONE.json')
    assert primary_done['status'] == fits['status'] == 'complete'
    assert len(fits['fits']) == 360 and len(fits['readouts']) == 240
    assert primary_done['fresh_seeds'] == 40
    assert sha(base/'analysis/RESULTS.json') == primary_done['results_sha256']
    assert sha(base/'LOCK.json') == fits['lock_sha256']
    assert sha(base/'reconcile_geometry.py') == done['source_sha256']
    inputs = answer['input_hashes']
    assert inputs == read(dest/'START.json')['input_hashes']
    for name, expected in inputs.items():
        assert sha(root/name) == expected, name
    inventory = {}
    for fit in fits['fits']:
        for name in [f'checkpoint_{e:04d}.npz' for e in (0,25,50,100,200,400)] + ['selected.npz','history.jsonl','config.json','result.json']:
            path = root/fit['run']/name
            inventory[str(path.relative_to(root))] = sha(path)
    for row in fits['readouts']:
        for name in ['scores.npz','selection.json','scaler.npz','linear.npz','mlp.npz']:
            path = root/row['readout_folder']/name
            inventory[str(path.relative_to(root))] = sha(path)
    digest = hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()
    assert len(inventory) == 4800
    assert digest == answer['prior_inventory_digest'] == read(base/'INDEPENDENT_AUDIT.json')['artifact_manifest_digest']
    expected_ids = {(f,s,c) for f in range(3) for s in range(10000,10040) for c in ['high','low','weighted']}
    assert {(a['fold'],a['seed'],a['condition']) for a in fits['fits']} == expected_ids
    panels = {}
    for f in range(3):
        folder = root/f'data/processed/fold_{f}'
        panel = read(folder/'manifest.json')['panel_local']['cDC2']
        assert len(panel) == len(set(panel)) == 20
        panels[f] = panel, pd.read_csv(folder/'genes.csv', index_col=0)
    # Independent array layout: snapshot, fold, seed, condition, marker, quantity.
    values = np.full((2,3,40,3,20,3), np.nan)
    labels = ['selected','epoch400']; conditions = ['high','low','weighted']
    columns = ['D','leverage','spectral_factor']
    rows = []; model_rows = []; controls = 0; worst_condition = 0.; min_rank_margin = np.inf
    for fit in fits['fits']:
        f,s,c = fit['fold'],fit['seed'],fit['condition']
        panel, genes = panels[f]
        assert sha(root/fit['run']/'selected.npz') == fit['selected_sha256']
        if fit['best_epoch'] == 400:
            with np.load(root/fit['run']/'selected.npz') as a, np.load(root/fit['run']/'checkpoint_0400.npz') as b:
                for key in ['W','b']:
                    np.testing.assert_array_equal(a[key], b[key])
            controls += 1
        for h, name in enumerate(['selected.npz','checkpoint_0400.npz']):
            path = root/fit['run']/name
            with np.load(path) as saved:
                W = saved['W'].astype(np.float64)
            assert W.shape == (8,2000) and np.isfinite(W).all()
            small_gram = W@W.T
            eigen = np.linalg.eigvalsh(small_gram)
            assert (eigen > 0).all()
            singular = np.sqrt(eigen[::-1])
            cutoff = 2000*np.finfo(float).eps*singular[0]
            assert singular[-1] > cutoff
            min_rank_margin = min(min_rank_margin, singular[-1]/cutoff)
            worst_condition = max(worst_condition, eigen[-1]/eigen[0])
            # p = diagonal of W^T (WW^T)^-1 W, without an SVD basis.
            projector_diag = np.sum(W*np.linalg.solve(small_gram,W), axis=0)
            np.testing.assert_allclose(projector_diag.sum(), 8, atol=1e-10, rtol=0)
            assert (projector_diag > 0).all() and (projector_diag <= 1+1e-10).all()
            # Explicit Gram rows for requested markers, not the producer's small-Gram shortcut.
            gram_rows = W[:,panel].T@W
            norms = np.sum(W[:,panel]**2,axis=0)
            D = norms**2 / np.sum(gram_rows**2,axis=1)
            p = projector_diag[panel]; r = D/p
            assert (D > 0).all() and (D <= p+1e-10).all() and (r <= 1+1e-10).all()
            values[h,f,s-10000,conditions.index(c)] = np.column_stack([D,p,r])
            identity = dict(checkpoint=labels[h],fold=f,seed=s,condition=c)
            model_rows.append(identity | dict(checkpoint_path=str(path.relative_to(root)),checkpoint_sha256=sha(path),
                rank=8,selected_epoch=fit['best_epoch'],rank_cutoff=cutoff,
                smallest_singular_value=singular[-1],largest_singular_value=singular[0]))
            for j,k in enumerate(panel):
                rows.append(identity | dict(marker_index=j,local_gene=k,gene_id=str(genes.index[k]),
                    symbol=str(genes.iloc[k].gene_symbols),D=D[j],leverage=p[j],spectral_factor=r[j]))
    assert np.isfinite(values).all() and controls == 22
    errors = {}

    def compare_table(name, records, keys, numeric, exact=()):
        actual = pd.read_csv(dest/(name+'.csv')).set_index(keys).sort_index()
        expected = pd.DataFrame(records).set_index(keys).sort_index()
        assert actual.index.is_unique and expected.index.equals(actual.index), name
        for col in exact:
            assert expected[col].astype(str).equals(actual[col].astype(str)), (name,col)
        a = actual[numeric].to_numpy(float); b = expected[numeric].to_numpy(float)
        np.testing.assert_allclose(a,b,atol=1e-12,rtol=1e-9,err_msg=name)
        errors[name] = float(np.max(np.abs(a-b)))

    mk = ['checkpoint','fold','seed','condition','marker_index']
    compare_table('marker_levels', rows,mk,columns,['local_gene','gene_id','symbol'])
    compare_table('models',model_rows,mk[:-1],['rank_cutoff','smallest_singular_value','largest_singular_value'],
                  ['checkpoint_path','checkpoint_sha256','rank','selected_epoch'])
    change_rows=[]; seed_rows=[]; fold_rows=[]; seed_levels=[]; fold_levels=[]; shift_rows=[]
    metrics=['D_change','leverage_change','spectral_factor_change','allocation_component','spectral_component']
    # Axis operations are separate from the producer's grouped-dataframe aggregation.
    changes = np.empty((2,2,3,40,20,5))
    for e,(a,b) in enumerate([(1,0),(2,1)]):
        first,second=values[:,:,:,b],values[:,:,:,a]
        delta=second-first
        alloc=.5*(first[...,2]+second[...,2])*delta[...,1]
        spectral=.5*(first[...,1]+second[...,1])*delta[...,2]
        changes[:,e]=np.concatenate([delta,alloc[...,None],spectral[...,None]],axis=-1)
    np.testing.assert_allclose(changes[...,0],changes[...,3]+changes[...,4],atol=1e-14,rtol=1e-10)
    fold=changes.mean(axis=4); seed=fold.mean(axis=2)
    lev_fold=values.mean(axis=4); lev_seed=lev_fold.mean(axis=1)
    for h in range(2):
        for i in range(40):
            for c in range(3):
                identity=dict(checkpoint=labels[h],seed=i+10000,condition=conditions[c])
                seed_levels.append(identity|dict(zip(columns,lev_seed[h,i,c])))
                for f in range(3):
                    fold_levels.append(identity|dict(fold=f)|dict(zip(columns,lev_fold[h,f,i,c])))
            for e in range(2):
                identity=dict(checkpoint=labels[h],seed=i+10000,endpoint=f'H{e+1}')
                seed_rows.append(identity|dict(zip(metrics,seed[h,e,i])))
                for f in range(3):
                    fold_rows.append(identity|dict(fold=f)|dict(zip(metrics,fold[h,e,f,i])))
                    panel,genes=panels[f]
                    for j,k in enumerate(panel):
                        change_rows.append(identity|dict(fold=f,marker_index=j,gene_id=str(genes.index[k]),
                            symbol=str(genes.iloc[k].gene_symbols),zero_leverage_endpoint=False,cross_zero_leverage=False)
                            |dict(zip(metrics,changes[h,e,f,i,j])))
    for e in range(2):
        for i in range(40):
            shift_rows.append(dict(endpoint=f'H{e+1}',seed=i+10000)|dict(zip(metrics,seed[1,e,i]-seed[0,e,i])))
    compare_table('paired_marker_changes',change_rows,['checkpoint','endpoint','fold','seed','marker_index'],metrics,
                  ['gene_id','symbol','zero_leverage_endpoint','cross_zero_leverage'])
    for name,records,keys,cols in [
        ('seed_changes',seed_rows,['checkpoint','endpoint','seed'],metrics),
        ('fold_changes',fold_rows,['checkpoint','endpoint','seed','fold'],metrics),
        ('seed_levels',seed_levels,['checkpoint','condition','seed'],columns),
        ('fold_levels',fold_levels,['checkpoint','condition','seed','fold'],columns),
        ('checkpoint_seed_differences',shift_rows,['endpoint','seed'],metrics)]:
        compare_table(name,records,keys,cols)
    primary=pd.read_csv(base/'analysis/fresh_seed_contrasts.csv').set_index('seed').sort_index()
    for e,(a,b) in enumerate([(1,0),(2,1)]):
        np.testing.assert_allclose(seed[0,e,:,0],primary[f'H{e+1}'],atol=1e-12,rtol=1e-9)
        did=(lev_seed[1,:,a,0]-lev_seed[0,:,a,0])-(lev_seed[1,:,b,0]-lev_seed[0,:,b,0])
        np.testing.assert_allclose(did,seed[1,e,:,0]-seed[0,e,:,0],atol=1e-14,rtol=1e-10)
    summary_rows_checked=0
    for category,records,keys in [('contrast_summary',seed_rows,['checkpoint','endpoint']),
                                 ('level_summary',seed_levels,['checkpoint','condition']),
                                 ('checkpoint_shift_summary',shift_rows,['endpoint'])]:
        for supplied in answer[category]:
            x=np.array([r[supplied['metric']] for r in records if all(r[k]==supplied[k] for k in keys)])
            assert len(x)==supplied['n']==40
            mean=x.mean();sd=np.sqrt(np.sum((x-mean)**2)/39)
            half=t.isf(.025,39)*sd/np.sqrt(40)
            np.testing.assert_allclose([supplied[k] for k in ['mean','sd','lower','upper']],
                                       [mean,sd,mean-half,mean+half],atol=1e-12,rtol=1e-9)
            summary_rows_checked+=1
    for row in answer['covariance_checks']:
        x=seed[labels.index(row['checkpoint']),int(row['endpoint'][1])-1]
        centered=x-x.mean(axis=0)
        cov=centered[:,3:].T@centered[:,3:]/39
        var=np.sum(centered[:,0]**2)/39
        np.testing.assert_allclose([row[k] for k in ['total_variance','allocation_variance','spectral_variance','covariance']],
                                   [var,cov[0,0],cov[1,1],cov[0,1]],atol=1e-20,rtol=1e-9)
        np.testing.assert_allclose(cov.sum(),var,atol=1e-20,rtol=1e-9)
    assert answer['rank_counts']=={'8':720}
    assert answer['zero_leverage_marker_levels']==answer['cross_zero_contrast_rows']==0
    assert answer['exact_selected_at_400_controls']==22
    for name,expected in inputs.items():
        assert sha(root/name)==expected
    assert sha(__file__)==source_sha
    receipt=dict(status='PASS',started_utc=started,completed_utc=datetime.now(timezone.utc).isoformat(),
        auditor_sha256=source_sha,producer_result_sha256=sha(dest/'RESULTS.json'),raw_weights=720,
        marker_levels=14400,paired_marker_changes=9600,summary_rows_checked=summary_rows_checked,
        artifact_hashes_checked=len(inventory),artifact_manifest_digest=digest,input_hashes_checked=len(inputs),
        exact_epoch400_controls=controls,rank_counts={'8':720},minimum_rank_cutoff_ratio=min_rank_margin,
        maximum_small_gram_condition_number=worst_condition,table_max_abs_discrepancies=errors,
        method='D from explicit 20x2000 Gram rows; p from WW^T solve; independent ndarray aggregation; no producer imports',
        scope='All saved weights and requested descriptive summaries; no fits, readouts, functional or causal claims')
    with (dest/'INDEPENDENT_AUDIT.json').open('x') as out:
        json.dump(receipt,out,indent=2,allow_nan=False)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('/work/rare-cell-study'))
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.root)
