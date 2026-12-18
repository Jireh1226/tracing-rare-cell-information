"""Independent complete-run CSV reconstruction; no producer imports or fitting."""
import csv
import gzip
import hashlib
import itertools
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import audit_followup_tables as A

HERE=Path(__file__).resolve().parent
METRICS=['mse','bias_squared','variation_skill','centered_r2']
FACTORS={
    'priority_factual':{('factual','1'):1,('factual','0'):-1},
    'priority_shuffled':{('shuffled','1'):1,('shuffled','0'):-1},
    'interaction':{('shuffled','1'):1,('shuffled','0'):-1,('factual','1'):-1,('factual','0'):1},
    'shuffle_uniform':{('shuffled','0'):1,('factual','0'):-1},
    'shuffle_priority':{('shuffled','1'):1,('factual','1'):-1},
}

def effects(path,seeds,extras,metrics):
    expected={}
    for group in {k[3:] for k in seeds}:
        for j,metric in enumerate(metrics):
            for name,weights in FACTORS.items():
                values=[sum(w*seeds[(str(seed),training,priority)+group][j]
                            for (training,priority),w in weights.items()) for seed in range(5)]
                expected[group+(metric,name)]=A.interval(values)
    A.compare_table(path,expected,extras+['metric','contrast'],['mean','low','high','n'])

def run():
    assert json.loads((HERE/'NAMED_DONE.json').read_text())['status']=='complete'
    folder=HERE/'named_scores';receipt=json.loads((folder/'SUMMARY.json').read_text())
    assert receipt['status']=='complete' and receipt['models']==60
    for name,h in receipt['output_hashes'].items():assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==h,name
    with gzip.open(folder/'raw_scores.csv.gz','rt') as stream:raw=list(csv.DictReader(stream))
    assert len(raw)==105600
    keys=['seed','training','priority','distribution','mode'];unitkeys=keys+['gene','donor']
    coverage=defaultdict(set);rep_groups=defaultdict(list);donorfold=defaultdict(set);variances=defaultdict(list)
    for row in raw:
        model=A.key(row,['fold','seed','training','priority']);unit=A.key(row,['distribution','mode','gene','donor','rep'])
        assert unit not in coverage[model];coverage[model].add(unit)
        donorfold[row['donor']].add(row['fold']);rep_groups[A.key(row,unitkeys)].append(row)
        yvar,ref,errvar,pvar,cov,gain,mse,bias=A.vector(row,['variance_sum','reference_variance_sum','error_variance_sum','prediction_variance_sum','covariance_sum','variation_gain','mse','bias_squared'])
        A.check(yvar,ref,'bijection preserves donor variance');A.check(gain,yvar-errvar,'variance identity')
        A.check(gain,2*cov-pvar,'covariance identity');A.check(mse,errvar+bias,'MSE decomposition')
        wanted=gain/ref if ref>0 else np.nan
        A.check(A.vector(row,['variation_skill','centered_r2']),[wanted,wanted],'both variance-normalized metrics')
        variances[A.key(row,['donor','gene'])].append(ref)
    assert all(len(v)==1 for v in donorfold.values()) and len(donorfold)==8
    assert set(coverage)=={tuple(map(str,(f,s)))+(t,str(p)) for f,s,t,p in itertools.product(range(3),range(5),['factual','shuffled'],[0,1])}
    for f in range(3):
        patterns=[v for k,v in coverage.items() if k[0]==str(f)];assert all(v==patterns[0] for v in patterns)
        assert len({v[2] for v in patterns[0]})==20 and len({v[3] for v in patterns[0]})==[3,2,3][f]
    for values in variances.values():A.check(values,np.repeat(values[0],len(values)),'fixed target donor variance')
    means={};meanrows=[]
    for key,rows in rep_groups.items():
        expected={'-1'} if key[3]=='factual' else set(map(str,range(10)))
        assert {r['rep'] for r in rows}==expected and len(rows)==len(expected)
        means[key]=A.average([A.vector(r,METRICS) for r in rows])
        meanrows.append(dict(zip(unitkeys,key))|dict(zip(METRICS,means[key])))
    assert len(means)==19200
    A.compare_table(folder/'scores.csv',means,unitkeys,METRICS)
    seeds=A.aggregate(meanrows,keys,METRICS,'donor')
    A.compare_table(folder/'seed_metrics.csv',seeds,keys+['gene'],METRICS)
    effects(folder/'contrasts.csv',seeds,['distribution','mode','gene'],METRICS)
    A.levels(folder/'levels.csv',seeds,keys[1:]+['gene'],METRICS)
    repkeys=keys+['rep'];repseed=A.aggregate([r for r in raw if r['rep']!='-1'],repkeys,METRICS,'donor')
    A.compare_table(folder/'repetition_seed_metrics.csv',repseed,repkeys+['gene'],METRICS)
    pooled=defaultdict(list)
    for k,v in repseed.items():pooled[k[:-2]+(k[-1],)].append(v)
    for k,v in pooled.items():
        assert len(v)==10;A.check(A.average(v),seeds[k],'MC mean equals primary seed metric')
    geo=A.read(folder/'geometry.csv');assert len(geo)==1200
    assert len({A.key(r,['fold','seed','training','priority','gene']) for r in geo})==len(geo)
    for r in geo:
        d,p,ratio=A.vector(r,['D','leverage','spectral_factor']);A.check(d,p*ratio,'D factorization')
        assert 0<=d<=p+1e-12 and 0<=ratio<=1+1e-10
    gkeys=['seed','training','priority'];gm=['D','leverage','spectral_factor']
    gs=A.aggregate(geo,gkeys,gm,'fold');A.compare_table(folder/'geometry_seed_metrics.csv',gs,gkeys+['gene'],gm)
    effects(folder/'geometry_contrasts.csv',gs,['gene'],gm)
    numerics=A.read(folder/'numerics.csv');assert len(numerics)==26400
    assert len({A.key(r,['fold','seed','training','priority','rep','gene','mode']) for r in numerics})==len(numerics)
    ranks=defaultdict(int)
    for r in numerics:
        rank=int(r['rank']);assert 0<=rank<=8;ranks[rank]+=1
        assert float(r['smallest_singular'])>=0 and np.isfinite(float(r['slope_norm']))
    return dict(status='PASS',models=60,raw_rows=len(raw),mean_rows=len(means),
        geometry_rows=len(geo),numerical_diagnostics=len(numerics),rank_counts=dict(ranks),
        unique_repetition_seed_rows=len(repseed),tables=A.REPORT,max_absolute_discrepancy=A.MAX_ERROR,
        no_training_or_predictive_fits=True)

if __name__=='__main__':print(json.dumps(run(),indent=2))
