"""Independent completed-budget CSV audit; does not fit any model."""
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import audit_followup_tables as A
from audit_channel_tables import add, mean

HERE=Path(__file__).resolve().parent
METRICS=['mse','bias_squared','variation_skill','centered_r2','covariance_sum','prediction_variance_sum']
KEYS=['seed','encoder','condition','epoch','cohort','distribution','corner','gene']
COHORTS=['n100','n250','n500','control100_r0','control100_r1','control100_r2']
REPORT={}


def aggregate():
    original={}
    oldkeys=['fold','seed','encoder','condition','epoch','gene','donor','distribution','corner']
    with (HERE/'channels/scores.csv').open() as stream:
        for row in csv.DictReader(stream):
            if row['decoder']=='refit' and row['task']=='marker' and row['corner'] in {'both','context','direct'}:
                original[A.key(row,oldkeys)]=A.vector(row,METRICS)
    individual,panels={},{}
    coverage=defaultdict(set);count=reproduced=0
    with (HERE/'readout_budget/scores.csv').open() as stream:
        for row in csv.DictReader(stream):
            count+=1;k=A.key(row,KEYS);value=A.vector(row,METRICS)
            add(individual,k,value);add(panels,k[:-1]+(row['donor'],'PANEL'),value)
            if row['gene'] not in {'CLEC10A','CD1C'}:
                add(panels,k[:-1]+(row['donor'],'OTHER_MARKERS'),value)
            model=A.key(row,['fold','seed','encoder','condition','epoch'])
            unit=A.key(row,['gene','donor','cohort','distribution','corner'])
            assert unit not in coverage[model];coverage[model].add(unit)
            budget=250 if row['cohort']=='n250' else 500 if row['cohort']=='n500' else 100
            assert int(row['budget'])==budget
            if row['cohort']=='n100':
                A.check(value,original[A.key(row,oldkeys)],'original100 raw reproduction');reproduced+=1
    assert count==230400 and reproduced==38400 and len(coverage)==120
    for model,units in coverage.items():
        genes={u[0] for u in units};donors={u[1] for u in units}
        assert len(genes)==20 and len(donors)==[3,2,3][int(model[0])]
        assert units==set(itertools.product(genes,donors,COHORTS,['factual','randomized'],['both','context','direct']))
    for k,record in panels.items():add(individual,k[:-2]+(k[-1],),mean(record))
    seeds={k:mean(record) for k,record in individual.items()}
    controls=defaultdict(list)
    for k,value in seeds.items():
        if k[4].startswith('control100_'):controls[k[:4]+('balanced100_mean',)+k[5:]].append(value)
    for k,values in controls.items():
        assert len(values)==3;seeds[k]=np.mean(values,axis=0)
    A.compare_table(HERE/'readout_budget/summary/seed_metrics.csv',seeds,KEYS,METRICS)
    REPORT.update(raw_rows=count,encoders=120,original100_rows_reproduced=reproduced,
                  balanced100_seed_rows=len(controls))
    return seeds


def intervals(seeds):
    selected={k:v for k,v in seeds.items() if k[-1] in {'PANEL','OTHER_MARKERS','CLEC10A','CD1C'}}
    A.levels(HERE/'readout_budget/summary/levels.csv',selected,KEYS[1:],METRICS)
    expected={}
    columns=['encoder','condition','epoch','cohort','distribution','corner','gene','metric','contrast']
    def values(enc,cond,ep,cohort,dist,corner,gene,j):
        return np.array([selected[(str(s),enc,cond,ep,cohort,dist,corner,gene)][j] for s in range(5)])
    for enc,cond,ep,dist,corner,gene in {(k[1],k[2],k[3],k[5],k[6],k[7]) for k in selected}:
        for j,metric in enumerate(METRICS):
            for first,second in [('n250','n100'),('n500','n100'),('n500','n250'),('balanced100_mean','n100'),('n500','balanced100_mean')]:
                delta=values(enc,cond,ep,first,dist,corner,gene,j)-values(enc,cond,ep,second,dist,corner,gene,j)
                expected[(enc,cond,ep,'',dist,corner,gene,metric,first+' minus '+second)]=A.interval(delta)
    for enc,ep,cohort,dist,corner,gene in {(k[1],k[3],k[4],k[5],k[6],k[7]) for k in selected}:
        effects={'weighted minus low':{'weighted':1,'low':-1}} if enc!='factorial' else {
            'marker minus uniform':{'m1_c0':1,'m0_c0':-1},'other minus uniform':{'m0_c1':1,'m0_c0':-1},
            'whole minus uniform':{'m1_c1':1,'m0_c0':-1},'interaction':{'m1_c1':1,'m1_c0':-1,'m0_c1':-1,'m0_c0':1}}
        for j,metric in enumerate(METRICS):
            for contrast,weights in effects.items():
                delta=sum(weight*values(enc,cond,ep,cohort,dist,corner,gene,j) for cond,weight in weights.items())
                expected[(enc,'',ep,cohort,dist,corner,gene,metric,contrast)]=A.interval(delta)
    for ep,dist,corner,gene in {(k[3],k[5],k[6],k[7]) for k in selected if k[1]=='factorial'}:
        for j,metric in enumerate(METRICS):
            for cohort in ['n250','n500']:
                gain=lambda co:values('factorial','m1_c0',ep,co,dist,corner,gene,j)-values('factorial','m0_c0',ep,co,dist,corner,gene,j)
                expected[('factorial','',ep,'',dist,corner,gene,metric,'marker gain change '+cohort+' minus n100')]=A.interval(gain(cohort)-gain('n100'))
    A.compare_table(HERE/'readout_budget/summary/contrasts.csv',expected,columns,['mean','low','high','n'])


def repetitions(seeds):
    groups=defaultdict(list);count=0
    folder=HERE/'readout_budget/summary'
    repaired=folder/'repetition_seed_metrics_v2.csv'
    path=repaired if repaired.exists() else folder/'repetition_seed_metrics.csv'
    with path.open() as stream:
        for row in csv.DictReader(stream):
            count+=1;k=A.key(row,KEYS);groups[k].append((int(row['rep']),A.vector(row,['variation_skill','centered_r2'])))
    for k,values in groups.items():
        assert len(values)==10 and {rep for rep,value in values}==set(range(10))
        A.check(np.mean([value for rep,value in values],axis=0),seeds[k][2:4],'repetition-before-seed aggregation')
    REPORT.update(repetition_seed_rows=count,repetition_mean_groups=len(groups),
                  repetition_table=str(path.relative_to(HERE)))


if __name__=='__main__':
    seeds=aggregate();intervals(seeds);repetitions(seeds)
    REPORT.update(status='PASS',tables=A.REPORT,max_absolute_discrepancy=A.MAX_ERROR,
        scope='Independent CSV/NumPy/SciPy reconstruction, no producer-function imports or fitting.')
    print(json.dumps(REPORT,indent=2))
