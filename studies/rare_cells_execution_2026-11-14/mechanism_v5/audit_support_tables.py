"""Independent support-by-mass CSV audit; no producer imports or model fitting."""
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import audit_followup_tables as A

HERE=Path(__file__).resolve().parent
METRICS=['mse','skill','bias_squared','positive_mse','zero_mse','variation_gain',
         'amplitude','zero_penalty','separation']
METRICS += [m+'_normalized' for m in ['bias_squared','variation_gain','amplitude','zero_penalty','separation']]
CORNER_A=('100','0.005');CORNER_B=('100','0.05')
CORNER_C=('1000','0.005');CORNER_D=('1000','0.05')
CONTRASTS={
    'support_at_low_mass':{CORNER_C:1,CORNER_A:-1},
    'support_at_high_mass':{CORNER_D:1,CORNER_B:-1},
    'mass_at_low_support':{CORNER_B:1,CORNER_A:-1},
    'mass_at_high_support':{CORNER_D:1,CORNER_C:-1},
    'interaction':{CORNER_D:1,CORNER_C:-1,CORNER_B:-1,CORNER_A:1},
    'high_support_low_mass_minus_low_support_high_mass':{CORNER_C:1,CORNER_B:-1},
}


def contrasts(path,seeds,extras,metrics):
    expected={}
    for group in {k[3:] for k in seeds}:
        for j,metric in enumerate(metrics):
            for contrast,weights in CONTRASTS.items():
                values=[sum(weight*seeds[(str(seed),support,mass)+group][j]
                            for (support,mass),weight in weights.items()) for seed in range(5)]
                expected[group+(metric,contrast)]=A.interval(values)
    A.compare_table(path,expected,extras+['metric','contrast'],['mean','low','high','n'])


def run():
    folder=HERE/'support_scores';receipt=json.loads((folder/'SUMMARY.json').read_text())
    assert receipt['status']=='complete'
    for file,h in receipt['output_hashes'].items():
        assert hashlib.sha256((folder/file).read_bytes()).hexdigest()==h,file
    raw=A.read(folder/'scores.csv');geo=A.read(folder/'geometry.csv')
    assert len(raw)==receipt['score_rows']==9600 and len(geo)==receipt['geometry_rows']==1200
    old=A.read(HERE/'output_scores/scores.csv')
    reference={A.key(r,['seed','donor','gene']):float(r['reference_mse']) for r in old}
    supports={(r['donor'],r['gene']):(r['n'],r['n_positive'],r['n_zero']) for r in old}
    donor_variance={(r['donor'],r['gene']):float(r['mse'])+float(r['variation_gain'])-float(r['bias_squared']) for r in old}
    coverage=defaultdict(set);keys=['seed','support','mass','mode'];max_identity=0.
    for row in raw:
        model=A.key(row,['fold','seed','support','mass']);unit=A.key(row,['mode','donor','gene'])
        assert unit not in coverage[model];coverage[model].add(unit)
        ref=float(row['reference_mse']);assert ref>0
        A.check(ref,reference[A.key(row,['seed','donor','gene'])],'original-low100 common reference')
        assert (row['n'],row['n_positive'],row['n_zero'])==supports[row['donor'],row['gene']]
        row['skill']=1-float(row['mse'])/ref
        for m in ['bias_squared','variation_gain','amplitude','zero_penalty','separation']:
            row[m+'_normalized']=float(row[m])/ref
        n,p,z=[int(row[m]) for m in ['n','n_positive','n_zero']];assert n==p+z
        recombined=sum(count*A.number(row[m]) for count,m in [(p,'positive_mse'),(z,'zero_mse')] if count)/n
        A.check(recombined,float(row['mse']),'stratum MSE identity')
        gain=float(row['variation_gain']);pieces=sum(float(row[m]) for m in ['amplitude','zero_penalty','separation'])
        A.check(gain,pieces,'component identity');max_identity=max(max_identity,abs(gain-pieces))
        A.check(float(row['mse'])+gain-float(row['bias_squared']),
                donor_variance[row['donor'],row['gene']],'invariant target variance')
    assert set(coverage)=={(str(f),str(s),n,m) for f,s,(n,m) in itertools.product(range(3),range(5),[CORNER_A,CORNER_B,CORNER_C,CORNER_D])}
    for f in range(3):
        patterns=[v for k,v in coverage.items() if k[0]==str(f)]
        assert all(v==patterns[0] for v in patterns)
        assert len({v[1] for v in patterns[0]})==[3,2,3][f]
        assert len({v[2] for v in patterns[0]})==20
        assert {v[0] for v in patterns[0]}=={'full','context','original'}
    count_columns=keys+['donor','gene','n','n_positive','n_zero']
    saved_counts=A.read(folder/'support_counts.csv')
    assert len(saved_counts)==len(raw) and {A.key(r,count_columns) for r in saved_counts}=={A.key(r,count_columns) for r in raw}
    seeds=A.aggregate(raw,keys,METRICS,'donor')
    A.compare_table(folder/'seed_metrics.csv',seeds,keys+['gene'],METRICS)
    contrasts(folder/'contrasts.csv',seeds,['mode','gene'],METRICS)
    A.levels(folder/'levels.csv',seeds,['support','mass','mode','gene'],METRICS)
    geometry_keys=['seed','support','mass'];gm=['D','leverage','spectral_factor']
    assert len({A.key(r,['fold']+geometry_keys+['gene']) for r in geo})==len(geo)
    for row in geo:
        d,p,r=A.vector(row,gm);assert 0<=d<=p+1e-12 and 0<=r<=1+1e-10
        A.check(d,p*r,'D=leverage*spectral factor')
    gs=A.aggregate(geo,geometry_keys,gm,'fold')
    A.compare_table(folder/'geometry_seed_metrics.csv',gs,geometry_keys+['gene'],gm)
    contrasts(folder/'geometry_contrasts.csv',gs,['gene'],gm)
    return dict(status='PASS',encoders=60,raw_score_rows=len(raw),geometry_rows=len(geo),
        original_reference_rows_checked=len(raw),max_component_identity_error=max_identity,
        tables=A.REPORT,max_absolute_discrepancy=A.MAX_ERROR,
        scope='Independent CSV/NumPy/SciPy reconstruction; all declared output hashes checked; no fitting.')


if __name__=='__main__':print(json.dumps(run(),indent=2))
