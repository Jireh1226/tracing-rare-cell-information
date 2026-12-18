"""Paired budget and objective contrasts; no outcome-dependent selection."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from summarize_readouts import panels,interval
from readout_budget import METRICS
from common import save,digest,now


def run(root):
    folder=HERE/'readout_budget';out=folder/'summary';out.mkdir(exist_ok=True)
    assert not (out/'SUMMARY.json').exists()
    receipt=json.loads((folder/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    assert all(digest(folder/n)==h for n,h in receipt['output_hashes'].items())
    a=pd.read_csv(folder/'scores.csv')
    keys=['seed','encoder','condition','epoch','cohort','distribution','corner']
    assert not a.duplicated(keys+['donor','gene']).any()
    seeds=panels(a,keys,METRICS,'donor')
    # The controls are three sampling sensitivities, not three independent seeds.
    controls=seeds[seeds.cohort.str.startswith('control')].groupby([k for k in keys if k!='cohort']+['gene'],as_index=False)[METRICS].mean()
    controls['cohort']='balanced100_mean';seeds=pd.concat([seeds,controls],ignore_index=True)
    seeds.to_csv(out/'seed_metrics.csv',index=False)
    z=seeds[seeds.gene.isin(['CLEC10A','CD1C','PANEL','OTHER_MARKERS'])]
    levels=[];contrasts=[]
    for key,g in z.groupby(keys[1:]+['gene']):
        ident=dict(zip(keys[1:]+['gene'],key))
        for m in METRICS:levels.append(ident|dict(metric=m)|interval(g.sort_values('seed')[m]))
    group=['encoder','condition','epoch','distribution','corner','gene']
    for key,g in z.groupby(group):
        ident=dict(zip(group,key))
        for m in METRICS:
            p=g.pivot(index='seed',columns='cohort',values=m).reindex(range(5))
            for first,second in [('n250','n100'),('n500','n100'),('n500','n250'),('balanced100_mean','n100'),('n500','balanced100_mean')]:
                contrasts.append(ident|dict(metric=m,contrast=first+' minus '+second)|interval(p[first]-p[second]))
    group=['encoder','epoch','cohort','distribution','corner','gene']
    for key,g in z.groupby(group):
        ident=dict(zip(group,key))
        for m in METRICS:
            p=g.pivot(index='seed',columns='condition',values=m).reindex(range(5))
            effects={'weighted minus low':p.weighted-p.low} if ident['encoder']!='factorial' else {
                'marker minus uniform':p.m1_c0-p.m0_c0,'other minus uniform':p.m0_c1-p.m0_c0,
                'whole minus uniform':p.m1_c1-p.m0_c0,'interaction':p.m1_c1-p.m1_c0-p.m0_c1+p.m0_c0}
            for contrast,v in effects.items():contrasts.append(ident|dict(metric=m,contrast=contrast)|interval(v))
    group=['epoch','distribution','corner','gene']
    for key,g in z[z.encoder=='factorial'].groupby(group):
        ident=dict(zip(group,key))|dict(encoder='factorial')
        for m in METRICS:
            p=g.pivot(index='seed',columns=['cohort','condition'],values=m).reindex(range(5))
            for n in ['n250','n500']:
                v=(p[n,'m1_c0']-p[n,'m0_c0'])-(p['n100','m1_c0']-p['n100','m0_c0'])
                contrasts.append(ident|dict(metric=m,contrast='marker gain change '+n+' minus n100')|interval(v))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    # Keep paired repetition-level donor averages to assess Monte Carlo noise.
    reps=[]
    for path in sorted((folder/'parts').glob('*.csv.gz')):
        raw=pd.read_csv(path);raw=raw[raw.distribution=='randomized']
        reps.append(panels(raw,keys+['rep'],['variation_skill','centered_r2'],'donor'))
    pd.concat(reps,ignore_index=True).to_csv(out/'repetition_seed_metrics.csv',index=False)
    num=pd.read_csv(folder/'numerics.csv.gz')
    num.groupby(keys+['gene','rep'],as_index=False)[['slope_norm','direct_slope','rank','smallest_singular']].mean().to_csv(out/'coefficient_diagnostics.csv',index=False)
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),levels=len(levels),contrasts=len(contrasts),
        original100_max_difference=receipt['original100_max_difference'],
        input_hashes={str(p.relative_to(root)):digest(p) for p in [folder/'scores.csv',folder/'SUMMARY.json',Path(__file__),Path(panels.__code__.co_filename)]}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(p.parse_args().root)
