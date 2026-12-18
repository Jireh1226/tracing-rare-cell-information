"""Local table-only audit; explicitly does not claim saved-weight replay."""
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent
BASE=HERE.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run():
    files={p.name:digest(p) for p in HERE.glob('*.csv')}
    result=json.loads((HERE/'RESULTS.json').read_text())
    done=json.loads((HERE/'DONE.json').read_text())
    assert done['status']=='complete' and done['results_sha256']==digest(HERE/'RESULTS.json')
    tables={p.stem:list(csv.DictReader(p.open())) for p in HERE.glob('*.csv')}
    values=np.full((2,3,40,3,20,3),np.nan)
    labels=['selected','epoch400'];conditions=['high','low','weighted']
    quantities=['D','leverage','spectral_factor']
    metrics=['D_change','leverage_change','spectral_factor_change','allocation_component','spectral_component']
    seen=set();panel_ids={}
    for row in tables['marker_levels']:
        h=labels.index(row['checkpoint']); f=int(row['fold']);s=int(row['seed'])-10000
        c=conditions.index(row['condition']);j=int(row['marker_index'])
        key=(h,f,s,c,j);assert key not in seen;seen.add(key)
        identity=tuple(row[k] for k in ['local_gene','gene_id','symbol'])
        assert panel_ids.setdefault((f,j),identity)==identity
        values[key]=[float(row[k]) for k in quantities]
    assert len(seen)==14400 and len(panel_ids)==60 and np.isfinite(values).all()
    D,p,r=np.moveaxis(values,-1,0)
    assert (D>0).all() and (p>0).all() and (p<=1).all() and (r<=1).all()
    np.testing.assert_allclose(D,p*r,atol=1e-14,rtol=1e-11)
    change=np.empty((2,2,3,40,20,5))
    for e,(a,b) in enumerate([(1,0),(2,1)]):
        first,second=values[:,:,:,b],values[:,:,:,a]
        delta=second-first
        change[:,e]=np.concatenate([delta,
            (.5*(first[...,2]+second[...,2])*delta[...,1])[...,None],
            (.5*(first[...,1]+second[...,1])*delta[...,2])[...,None]],axis=-1)
    np.testing.assert_allclose(change[...,0],change[...,3]+change[...,4],atol=1e-14)
    fold=change.mean(axis=4);seed=fold.mean(axis=2)
    level_fold=values.mean(axis=4);level_seed=level_fold.mean(axis=1)
    errors={};counts={}
    for name in ['paired_marker_changes','fold_changes','seed_changes','fold_levels','seed_levels','checkpoint_seed_differences']:
        maxerr=0.;unique=set()
        for row in tables[name]:
            s=int(row['seed'])-10000
            if name=='checkpoint_seed_differences':
                e=int(row['endpoint'][1])-1;expected=seed[1,e,s]-seed[0,e,s];cols=metrics;key=(e,s)
            else:
                h=labels.index(row['checkpoint'])
                if 'condition' in row:
                    c=conditions.index(row['condition']);cols=quantities
                    if name=='seed_levels': expected=level_seed[h,s,c];key=(h,s,c)
                    else:
                        f=int(row['fold']);expected=level_fold[h,f,s,c];key=(h,f,s,c)
                else:
                    e=int(row['endpoint'][1])-1;cols=metrics
                    if name=='seed_changes': expected=seed[h,e,s];key=(h,e,s)
                    else:
                        f=int(row['fold'])
                        if name=='fold_changes':expected=fold[h,e,f,s];key=(h,e,f,s)
                        else:
                            j=int(row['marker_index']);expected=change[h,e,f,s,j];key=(h,e,f,s,j)
                            assert row['zero_leverage_endpoint']==row['cross_zero_leverage']=='False'
                            assert tuple(row[k] for k in ['gene_id','symbol'])==panel_ids[(f,j)][1:]
            assert key not in unique;unique.add(key)
            actual=np.array([float(row[k]) for k in cols])
            np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-9)
            maxerr=max(maxerr,float(np.max(abs(actual-expected))))
        expected_counts={'paired_marker_changes':9600,'fold_changes':480,'seed_changes':160,
                         'fold_levels':720,'seed_levels':240,'checkpoint_seed_differences':80}
        assert len(unique)==expected_counts[name]
        errors[name]=maxerr;counts[name]=len(unique)
    for e,(a,b) in enumerate([(1,0),(2,1)]):
        shifts=level_seed[1]-level_seed[0]
        np.testing.assert_allclose(seed[1,e,:,0]-seed[0,e,:,0],shifts[:,a,0]-shifts[:,b,0],atol=1e-14)
    summary_count=0
    for category in ['contrast_summary','level_summary','checkpoint_shift_summary']:
        for row in result[category]:
            if category=='contrast_summary':
                x=seed[labels.index(row['checkpoint']),int(row['endpoint'][1])-1,:,metrics.index(row['metric'])]
            elif category=='level_summary':
                x=level_seed[labels.index(row['checkpoint']),:,conditions.index(row['condition']),quantities.index(row['metric'])]
            else:x=(seed[1]-seed[0])[int(row['endpoint'][1])-1,:,metrics.index(row['metric'])]
            mean=x.mean();sd=x.std(ddof=1);half=t.isf(.025,39)*sd/np.sqrt(40)
            assert row['n']==40
            np.testing.assert_allclose([row[k] for k in ['mean','sd','lower','upper']],
                                      [mean,sd,mean-half,mean+half],atol=1e-12,rtol=1e-9)
            summary_count+=1
    for row in result['covariance_checks']:
        x=seed[labels.index(row['checkpoint']),int(row['endpoint'][1])-1]
        centered=x-x.mean(axis=0);matrix=centered[:,3:].T@centered[:,3:]/39
        variance=np.dot(centered[:,0],centered[:,0])/39
        np.testing.assert_allclose([row[k] for k in ['total_variance','allocation_variance','spectral_variance','covariance']],
            [variance,matrix[0,0],matrix[1,1],matrix[0,1]],atol=1e-20,rtol=1e-9)
        np.testing.assert_allclose(matrix.sum(),variance,atol=1e-20,rtol=1e-9)
    primary=list(csv.DictReader((BASE/'analysis/fresh_seed_contrasts.csv').open()))
    for row in primary:
        for e in range(2):
            np.testing.assert_allclose(seed[0,e,int(row['seed'])-10000,0],float(row[f'H{e+1}']),atol=1e-12)
    fits=json.loads((BASE/'FITS_DONE.json').read_text())['fits']
    fitted={(a['fold'],a['seed'],a['condition']):a for a in fits};model_keys=set()
    for row in tables['models']:
        key=(int(row['fold']),int(row['seed']),row['condition']);fit=fitted[key]
        model_key=(row['checkpoint'],*key);assert model_key not in model_keys;model_keys.add(model_key)
        assert int(row['rank'])==8 and int(row['selected_epoch'])==fit['best_epoch']
        filename='selected.npz' if row['checkpoint']=='selected' else 'checkpoint_0400.npz'
        assert row['checkpoint_path']==fit['run']+'/'+filename
        assert row['checkpoint_sha256']==result['input_hashes'][row['checkpoint_path']]
        if row['checkpoint']=='selected':assert row['checkpoint_sha256']==fit['selected_sha256']
        if fit['best_epoch']==400:
            f,s,c=key;np.testing.assert_array_equal(values[0,f,s-10000,conditions.index(c)],values[1,f,s-10000,conditions.index(c)])
    assert len(model_keys)==720
    for name,h in files.items():assert digest(HERE/name)==h
    receipt=dict(status='PASS_TABLES_ONLY',utc=datetime.now(timezone.utc).isoformat(),auditor_sha256=digest(Path(__file__)),
        producer_results_sha256=digest(HERE/'RESULTS.json'),counts=counts,summary_rows_checked=summary_count,
        max_absolute_discrepancy=errors,raw_weight_replay=False,
        scope='CSV arithmetic and coverage, primary reproduction, all summary intervals/covariance/DID, model/panel consistency; not raw weights or remote input hashes')
    with (HERE/'INDEPENDENT_TABLE_AUDIT.json').open('x') as out:json.dump(receipt,out,indent=2)
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':run()
