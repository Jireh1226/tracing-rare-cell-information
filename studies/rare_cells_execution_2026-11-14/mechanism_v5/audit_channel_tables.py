"""Independent channel/oracle CSV audit; no study producer imports or fits."""
import csv
import itertools
import json
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import audit_followup_tables as A

HERE = Path(__file__).resolve().parent
METRICS = ['mse','bias_squared','variation_skill','centered_r2','covariance_sum','prediction_variance_sum']
KEYS = ['seed','encoder','condition','epoch','distribution','corner','decoder','task','gene']
SELECTED = {'PANEL','OTHER_MARKERS','CLEC10A','CD1C'}
REPORT = {}


def add(store, key, value):
    if key not in store:
        store[key] = [np.zeros(len(value)),np.zeros(len(value),int)]
    finite = np.isfinite(value)
    store[key][0][finite] += value[finite]
    store[key][1][finite] += 1


def mean(record):
    sums, counts = record
    return np.divide(sums, counts, out=np.full_like(sums,np.nan), where=counts>0)


def channel_scores():
    individual, panels = {}, {}
    coverage = defaultdict(set)
    support = Counter()
    identity_error = 0.0
    count = 0
    both = defaultdict(dict)
    with (HERE/'channels/scores.csv').open() as stream:
        for row in csv.DictReader(stream):
            count += 1
            k = A.key(row, KEYS)
            value = A.vector(row, METRICS)
            add(individual,k,value)
            pk = k[:-1]+(row['donor'],'PANEL')
            add(panels,pk,value)
            if row['gene'] not in {'CD1C','CLEC10A'}:
                add(panels,k[:-1]+(row['donor'],'OTHER_MARKERS'),value)
            model = A.key(row,['fold','seed','encoder','condition','epoch'])
            unit = A.key(row,['gene','donor','distribution','corner','decoder','task'])
            assert unit not in coverage[model]
            coverage[model].add(unit)
            expected_reps = 1 if row['distribution']=='factual' else 10
            for field in ['n','mse','bias_squared','variance_sum','reference_variance_sum',
                          'error_variance_sum','prediction_variance_sum','covariance_sum','variation_gain']:
                assert int(row[field+'_valid_reps']) == expected_reps
            assert 0 <= int(row['mc_count']) <= expected_reps
            support[(row['distribution'],row['centered_r2_valid_reps'])] += 1
            dimension = 1 if row['task']=='marker' else 19
            values = {field:float(row[field]) for field in
                      ['mse','bias_squared','variance_sum','reference_variance_sum',
                       'error_variance_sum','prediction_variance_sum','covariance_sum','variation_gain']}
            errors = [values['mse']-values['bias_squared']-values['error_variance_sum']/dimension,
                      values['variation_gain']-values['variance_sum']+values['error_variance_sum'],
                      values['variation_gain']-2*values['covariance_sum']+values['prediction_variance_sum']]
            if values['reference_variance_sum']>0:
                errors += [float(row['variation_skill'])-values['variation_gain']/values['reference_variance_sum']]
            assert max(map(abs,errors))<2e-9
            identity_error=max(identity_error,max(map(abs,errors)))
            if row['corner']=='both' and row['decoder'] in {'fixed','refit'}:
                bk=A.key(row,['fold','seed','encoder','condition','epoch','gene','donor','distribution','task'])
                both[bk][row['decoder']]=value
    assert count==281600 and len(coverage)==120
    for model,units in coverage.items():
        genes={u[0] for u in units};donors={u[1] for u in units}
        assert len(genes)==20 and len(donors)==[3,2,3][int(model[0])]
        decoders=['fixed','refit'] if model[2]=='pca' else ['fixed','refit','original']
        expected=set(itertools.product(genes,donors,['factual','randomized'],
                     ['neither','context','direct','both'],decoders,['marker','complement']))
        assert units==expected
    for pair in both.values():
        A.check(pair['fixed'],pair['refit'],'BOTH fixed/refit identity')
    for k,record in panels.items():
        add(individual,k[:-2]+(k[-1],),mean(record))
    seeds={k:mean(record) for k,record in individual.items()}
    A.compare_table(HERE/'channels/summary/seed_metrics.csv',seeds,KEYS,METRICS)
    REPORT['channel_raw']={'rows':count,'encoders':120,'max_metric_identity_error':identity_error,
        'both_fixed_refit_pairs':len(both),'centered_r2_support':{str(k):v for k,v in support.items()}}
    return seeds


def channel_intervals(seeds):
    selected={k:v for k,v in seeds.items() if k[-1] in SELECTED}
    A.levels(HERE/'channels/summary/levels.csv',selected,KEYS[1:],METRICS)
    expected={}
    columns=['encoder','condition','epoch','distribution','corner','decoder','task','gene','metric','contrast']
    def values(enc,cond,ep,dist,corner,decoder,task,gene,j):
        return np.array([selected[(str(s),enc,cond,ep,dist,corner,decoder,task,gene)][j] for s in range(5)])
    source_groups={(k[1],k[2],k[3],k[4],k[6],k[7],k[8]) for k in selected}
    for enc,cond,ep,dist,decoder,task,gene in source_groups:
        for j,metric in enumerate(METRICS):
            for first,second in [('both','context'),('both','direct'),('both','neither'),('direct','neither')]:
                difference=values(enc,cond,ep,dist,first,decoder,task,gene,j)-values(enc,cond,ep,dist,second,decoder,task,gene,j)
                expected[(enc,cond,ep,dist,'',decoder,task,gene,metric,first+' minus '+second)]=A.interval(difference)
    decoder_groups={(k[1],k[2],k[3],k[4],k[5],k[7],k[8]) for k in selected}
    for enc,cond,ep,dist,corner,task,gene in decoder_groups:
        for j,metric in enumerate(METRICS):
            difference=values(enc,cond,ep,dist,corner,'refit',task,gene,j)-values(enc,cond,ep,dist,corner,'fixed',task,gene,j)
            expected[(enc,cond,ep,dist,corner,'',task,gene,metric,'refit minus fixed')]=A.interval(difference)
    condition_groups={(k[1],k[3],k[4],k[5],k[6],k[7],k[8]) for k in selected}
    for enc,ep,dist,corner,decoder,task,gene in condition_groups:
        effects={'weighted minus low':{'weighted':1,'low':-1}} if enc!='factorial' else {
            name.replace('whole_minus_uniform','whole minus uniform'):{f'm{m}_c{c}':v for (m,c),v in coefficients.items()}
            for name,coefficients in A.FACTORS.items() if name!='marker_minus_other'}
        for j,metric in enumerate(METRICS):
            for contrast,coefficients in effects.items():
                difference=sum(weight*values(enc,cond,ep,dist,corner,decoder,task,gene,j) for cond,weight in coefficients.items())
                expected[(enc,'',ep,dist,corner,decoder,task,gene,metric,contrast)]=A.interval(difference)
    A.compare_table(HERE/'channels/summary/contrasts.csv',expected,columns,['mean','low','high','n'])
    return selected


def monte_carlo(seeds):
    rows=A.read(HERE/'channels/summary/paired_mc_seed_repetitions.csv')
    keys=['seed','encoder','condition','epoch','decoder','task','gene']
    grouped=defaultdict(list)
    for row in rows:
        grouped[A.key(row,keys)].append(row)
    expected={}
    for k,rr in grouped.items():
        assert len(rr)==10 and {int(row['rep']) for row in rr}==set(range(10))
        data=np.array([A.vector(row,['both_minus_context','both_minus_direct']) for row in rr])
        seed,enc,cond,ep,dec,task,gene=k
        lookup=lambda corner:seeds[(seed,enc,cond,ep,'randomized',corner,dec,task,gene)][2]
        A.check(data.mean(0),[lookup('both')-lookup('context'),lookup('both')-lookup('direct')], 'paired MC aggregation')
        expected[k]=np.array([data[:,0].mean(),data[:,0].std(ddof=1),10,data[:,1].mean(),data[:,1].std(ddof=1),10])
    with (HERE/'channels/summary/paired_mc_precision.csv').open() as stream:
        reader=csv.reader(stream)
        for _ in range(3):next(reader)
        actual={tuple(row[:7]):np.array([float(v) for v in row[7:]]) for row in reader}
    assert set(actual)==set(expected)
    for k in expected:A.check(actual[k],expected[k],'MC paired precision')
    REPORT['paired_mc']={'repetition_rows':len(rows),'precision_rows':len(actual)}


def oracle_tables():
    folder=HERE/'channel_oracle';rows=A.read(folder/'scores.csv')
    assert len(rows)==6400 and {int(r['rank']) for r in rows}=={7}
    refs=defaultdict(list)
    for row in rows:
        r2,S,tau,var=A.vector(row,['oracle_r2','signal_variance','residual_context_variance','marker_variance'])
        assert S>=0 and tau>=0 and var>0 and 0<=r2<=1 and S/var<=1+1e-12
        A.check(r2,S/(S+tau),'oracle scalar identity')
        refs[(row['donor'],row['gene'])].append(var)
    for values in refs.values():A.check(values,np.repeat(values[0],len(values)),'oracle marker variance')
    keys=['seed','encoder','condition','epoch'];metrics=['oracle_r2','signal_variance','residual_context_variance','marker_variance']
    seeds=A.aggregate(rows,keys,metrics,'donor')
    A.compare_table(folder/'seed_metrics.csv',seeds,keys+['gene'],metrics)
    selected={k:v for k,v in seeds.items() if k[-1] in SELECTED}
    A.levels(folder/'levels.csv',selected,keys[1:]+['gene'],metrics)
    expected={}
    for enc,ep,gene in {(k[1],k[3],k[4]) for k in selected}:
        effects={'weighted minus low':{'weighted':1,'low':-1}} if enc!='factorial' else {
            'whole minus uniform':{'m1_c1':1,'m0_c0':-1},'marker_at_c0':{'m1_c0':1,'m0_c0':-1},
            'other_at_m0':{'m0_c1':1,'m0_c0':-1},'interaction':{'m1_c1':1,'m1_c0':-1,'m0_c1':-1,'m0_c0':1}}
        for contrast,coefficients in effects.items():
            values=[sum(weight*selected[(str(seed),enc,cond,ep,gene)][0] for cond,weight in coefficients.items()) for seed in range(5)]
            expected[(enc,ep,gene,contrast)]=A.interval(values)
    A.compare_table(folder/'contrasts.csv',expected,['encoder','epoch','gene','contrast'],['mean','low','high','n'])
    REPORT['oracle_raw']={'rows':len(rows),'all_residualization_ranks':7,
        'scope':'Per-donor empirical-product linear capacity using held-out moments; not predictive performance.'}


if __name__=='__main__':
    seeds=channel_scores()
    selected=channel_intervals(seeds)
    monte_carlo(selected)
    oracle_tables()
    REPORT.update(status='PASS',tables=A.REPORT,max_absolute_discrepancy=A.MAX_ERROR,
        scope='Independent CSV/NumPy/SciPy reconstruction; no producer function imports, fitting, or training.')
    print(json.dumps(REPORT,indent=2))
