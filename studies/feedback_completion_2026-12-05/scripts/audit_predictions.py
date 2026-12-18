"""Independent replay of count/MSE aggregation and saved-model predictions."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score
from followup_common import HERE,load_context,sha,write_json,utc,log,verify_frozen

def main():
    verify_frozen()
    freeze=json.loads((HERE/'FREEZE.json').read_text())
    for path,digest in freeze['existing_source_files'].items(): assert sha(path)==digest
    evaluation=json.loads((HERE/'EVALUATION_FREEZE.json').read_text())
    for rel,digest in evaluation['files'].items(): assert sha(HERE/rel)==digest
    refs=sorted((HERE/'results/references').glob('*.json'))
    units=sorted((HERE/'results/units').glob('*.json'))
    assert len(refs)==12 and len(units)==36,(len(refs),len(units))
    records=[]
    for f in refs: records.append(json.loads(f.read_text()))
    for f in units:
        unit=json.loads(f.read_text());records.extend(unit['records'])
        for path,digest in unit['old_sources_unchanged'].items(): assert sha(path)==digest
    assert len(records)==588
    control_checks=0
    for receipt in (HERE/'fits').glob('*/*.json'):
        if receipt.name=='DONE.json': continue
        info=json.loads(receipt.read_text())
        assert sha(receipt.with_suffix('.npz'))==info['model_sha256']
        assert sha(info['source_model'])==info['source_sha256']
        assert info['initial_prediction_max_difference']==0
        ctrl=HERE/'controls'/receipt.parent.name/receipt.name
        if ctrl.exists():
            control=json.loads(ctrl.read_text())
            for k in ['batch_order_sha256','epochs','updates','seed','source_sha256']:
                assert info[k]==control[k],k
            assert max(control['original_checkpoint_max_difference'].values())<=1e-6
            control_checks+=1
    assert control_checks==6
    sample_pair_checks=0;expected_data={}
    for done in (HERE/'fits').glob('*/DONE.json'):
        fits=json.loads(done.read_text())['fits'];assert len(fits)==2
        original_manifest=Path(fits[0]['source_model']).parent/'BEFORE_FITTING.json'
        for path,digest in json.loads(original_manifest.read_text())['source_hashes'].items():
            if Path(path).suffix!='.npz': continue
            assert path not in expected_data or expected_data[path]==digest
            expected_data[path]=digest
        assert fits[0]['batch_order_sha256']==fits[1]['batch_order_sha256']
        arrays=[]
        for info in fits:
            with np.load(done.parent/f"{info['condition']}.npz") as saved:
                arrays.append(saved['cell_id'].copy())
                with np.load(info['source_model']) as original:
                    assert np.array_equal(saved['cell_id'],original['cell_id'])
                    assert np.array_equal(saved['weights'],original['weights'])
        assert np.array_equal(arrays[0],arrays[1])
        sample_pair_checks+=1
    assert sample_pair_checks==36
    for path,digest in expected_data.items(): assert sha(path)==digest,path
    # Group by dataset/fold so raw data are loaded once per fold.
    records.sort(key=lambda r:(r['pop'],r['fold']))
    context_key=None;ctx=None;checked_counts=0;checked_mse=0;max_probability_error=0.;max_marker_error=0.;max_ridge_error=0.;threshold_checks=0
    tested_ids={p:set() for p in ['Vd2','MAIT','cDC2']};tested_targets={p:0 for p in tested_ids}
    for r in records:
        key=(r['pop'],r['fold'])
        if key!=context_key:
            ctx=load_context(*key);context_key=key
            current=set(ctx['meta']['cell_id'][ctx['ix']['test']])
            assert not tested_ids[r['pop']]&current
            tested_ids[r['pop']].update(current)
            tested_targets[r['pop']]+=int(ctx['labels'][ctx['ix']['test']].sum())
            for k,l in [('training','validation'),('training','test'),('validation','test')]:
                assert not set(ctx['meta']['donor'][ctx['ix'][k]])&set(ctx['meta']['donor'][ctx['ix'][l]])
        path=HERE/r['predictions'];assert sha(path)==r['prediction_sha256']
        with np.load(path) as a:
            ids={k:a[f'{k}_ids'] for k in ['training','validation','test']}
            for k in ids: assert np.array_equal(ids[k],ctx['meta']['cell_id'][ctx['ix'][k]])
            for k in ids:
                assert np.array_equal(a[k+'_target'],ctx['labels'][ctx['ix'][k]])
                assert np.array_equal(a[k+'_group'],ctx['groups'][ctx['ix'][k]])
            for k,l in [('training','validation'),('training','test'),('validation','test')]: assert not set(ids[k])&set(ids[l])
            yt=a['test_target'].astype(bool);pv=a['validation_probability'];yv=a['validation_target'].astype(bool)
            pt=a['test_probability'];gt=a['test_group'];gv=a['validation_group']
            assert np.array_equal(yt,ctx['labels'][ctx['ix']['test']])
            assert np.isfinite(pt).all() and np.isfinite(pv).all()
            ap=np.mean([average_precision_score(yt[gt==g],pt[gt==g]) for g in np.unique(gt)])
            assert np.isclose(ap,r['AP'],atol=1e-12)
            for budget,q in r['thresholds'].items():
                t=q['threshold'];negative=pv[~yv];limit=int(np.floor(float(budget)*len(negative)))
                assert np.count_nonzero(negative>=t)<=limit
                next_lower=negative[negative<t].max()
                assert np.count_nonzero(negative>=next_lower)>limit
                threshold_checks+=1
                for y,p,g,label in [(yt,pt,gt,'test'),(yv,pv,gv,'validation')]:
                    for group in [None,*np.unique(g)]:
                        mask=np.ones(len(y),bool) if group is None else g==group
                        truth=y[mask];called=p[mask]>=t
                        actual={'TP':int(np.count_nonzero(called&truth)), 'FN':int(np.count_nonzero(~called&truth)),
                                'FP':int(np.count_nonzero(called&~truth)),'TN':int(np.count_nonzero(~called&~truth))}
                        expected=q[label] if group is None else q[label+'_by_group'][str(group)]
                        for k,v in actual.items(): assert v==expected[k];checked_counts+=1
                        assert expected['positives']==actual['TP']+actual['FN']
                        assert expected['negatives']==actual['FP']+actual['TN']
            if 'marker' in r:
                truth=a['marker_measured'];dec=a['marker_decoder'];ridge=a['marker_ridge']
                for pred,field in [(dec,'decoder_marker_mse'),(ridge,'ridge_marker_mse'),(np.maximum(ridge,0),'ridge_clipped_marker_mse')]:
                    mse=np.mean([np.mean((pred[(gt==g)&yt]-truth[(gt==g)&yt])**2) for g in np.unique(gt)])
                    assert np.isclose(mse,r['marker'][field],atol=1e-10);checked_mse+=1
            # Independent score replay from stored coefficients and expression/model files.
            sub=np.unique(np.linspace(0,len(pt)-1,min(32,len(pt)),dtype=int))
            xx=ctx['x'][ctx['ix']['test'][sub]]
            D=b=None
            if r['representation']=='all_genes': z=xx.toarray().astype(float)
            elif r['representation']=='untied':
                with np.load(HERE/'fits'/r['unit']/f"{r['condition']}.npz") as m:
                    enc=m['encoder'].astype(float);D=m['decoder'].astype(float);b=m['bias'].astype(float)
                z=np.asarray(xx@enc.T)
            else:
                with np.load(ctx['source'](r['draw'])/f"models_{r['condition']}.npz") as m:
                    if r['representation']=='pca':
                        enc=m['components'].astype(float)[:r['d']];mu=m['mean'].astype(float);D=enc;b=mu-enc.T@(enc@mu)
                    else: enc=m[f"W_{r['d']}"] .astype(float);D=enc;b=m[f"b_{r['d']}"] .astype(float)
                z=np.asarray(xx@enc.T)
            standard64=(z-a['standardization_mean'])/a['standardization_sd']
            standard=standard64.astype(np.float32)
            replay=expit(standard@a['classifier_coef'][0]+a['classifier_intercept'][0])
            diff=float(np.max(np.abs(replay-pt[sub])));max_probability_error=max(max_probability_error,diff)
            assert diff<1e-6,(r['pop'],r['representation'],r['d'],diff)
            if 'marker' in r:
                mk=ctx['markers'];pr=z@D[:,mk]+b[mk]
                if r['representation']!='pca': pr=np.maximum(pr,0)
                dd=float(np.max(np.abs(pr-a['marker_decoder'][sub])))
                max_marker_error=max(max_marker_error,dd);assert dd<1e-6
                truth=np.asarray(xx[:,mk].toarray(),float)
                assert np.array_equal(truth,a['marker_measured'][sub])
                rr=(standard64@a['ridge_coef'])*a['ridge_target_sd']+a['ridge_target_mean']
                dr=float(np.max(np.abs(rr-a['marker_ridge'][sub])))
                max_ridge_error=max(max_ridge_error,dr);assert dr<1e-6
    assert tested_targets=={'Vd2':1619,'MAIT':2712,'cDC2':318},tested_targets
    out={'utc':utc(),'status':'passed','records':len(records),'integer_count_checks':checked_counts,
         'matched_control_checks':control_checks,'frozen_files_unchanged':True,
         'same_sample_and_batch_order_pairs':sample_pair_checks,
         'original_data_files_matching_pre_fit_hashes':len(expected_data),
         'unique_test_cells':{p:len(v) for p,v in tested_ids.items()},'unique_test_targets':tested_targets,
         'threshold_optimality_checks':threshold_checks,'marker_mse_checks':checked_mse,
         'max_independent_probability_replay_error':max_probability_error,
         'max_independent_decoder_replay_error':max_marker_error,
         'max_independent_ridge_replay_error':max_ridge_error}
    write_json(HERE/'results/AUDIT.json',out);log('independent_prediction_audit_passed',**{k:v for k,v in out.items() if k!='utc'})
    print(json.dumps(out,indent=2))

if __name__=='__main__': main()
