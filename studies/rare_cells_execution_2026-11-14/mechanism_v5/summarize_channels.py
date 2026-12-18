"""Keep source contrasts paired, including Monte Carlo precision accounting."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from summarize_readouts import panels,interval
from common import save,digest,now


def run(root):
    folder=HERE/'channels';out=folder/'summary';out.mkdir(exist_ok=True)
    assert not (out/'SUMMARY.json').exists()
    receipt=json.loads((folder/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    assert all(digest(folder/n)==h for n,h in receipt['output_hashes'].items())
    a=pd.read_csv(folder/'scores.csv');keys=['seed','encoder','condition','epoch','distribution','corner','decoder','task']
    metrics=['mse','bias_squared','variation_skill','centered_r2','covariance_sum','prediction_variance_sum']
    assert not a.duplicated(keys+['donor','gene']).any()
    seeds=panels(a,keys,metrics,'donor');seeds.to_csv(out/'seed_metrics.csv',index=False)
    z=seeds[seeds.gene.isin(['PANEL','OTHER_MARKERS','CLEC10A','CD1C'])];levels=[];contrasts=[]
    for key,g in z.groupby(keys[1:]+['gene']):
        ident=dict(zip(keys[1:]+['gene'],key))
        for m in metrics:levels.append(ident|dict(metric=m)|interval(g.sort_values('seed')[m]))
    group=['encoder','condition','epoch','distribution','decoder','task','gene']
    for key,g in z.groupby(group):
        ident=dict(zip(group,key))
        for m in metrics:
            p=g.pivot(index='seed',columns='corner',values=m).reindex(range(5))
            for first,second in [('both','context'),('both','direct'),('both','neither'),('direct','neither')]:
                contrasts.append(ident|dict(metric=m,contrast=first+' minus '+second)|interval(p[first]-p[second]))
    group=['encoder','condition','epoch','distribution','corner','task','gene']
    for key,g in z[z.decoder.isin(['refit','fixed'])].groupby(group):
        ident=dict(zip(group,key))
        for m in metrics:
            p=g.pivot(index='seed',columns='decoder',values=m).reindex(range(5))
            contrasts.append(ident|dict(metric=m,contrast='refit minus fixed')|interval(p.refit-p.fixed))
    group=['encoder','epoch','distribution','corner','decoder','task','gene']
    for key,g in z.groupby(group):
        ident=dict(zip(group,key));factorial=ident['encoder']=='factorial'
        for m in metrics:
            p=g.pivot(index='seed',columns='condition',values=m).reindex(range(5))
            effects={'weighted minus low':p.weighted-p.low} if not factorial else {
                'whole minus uniform':p.m1_c1-p.m0_c0,'marker_at_c0':p.m1_c0-p.m0_c0,
                'other_at_m0':p.m0_c1-p.m0_c0,'marker_at_c1':p.m1_c1-p.m0_c1,
                'other_at_m1':p.m1_c1-p.m1_c0,'interaction':p.m1_c1-p.m1_c0-p.m0_c1+p.m0_c0}
            for contrast,v in effects.items():contrasts.append(ident|dict(metric=m,contrast=contrast)|interval(v))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False);pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    # Numerical uncertainty of paired source changes. Preserve within-repetition
    # pairing, then average genes within donor and donors equally before MC SD.
    chunks=[]
    for path in sorted((folder/'parts').glob('*.csv.gz')):
        raw=pd.read_csv(path);raw=raw[raw.distribution=='randomized']
        base=['seed','encoder','condition','epoch','decoder','task','gene','donor','rep']
        p=raw.pivot(index=base,columns='corner',values='variation_skill').reset_index()
        p['both_minus_context']=p.both-p.context;p['both_minus_direct']=p.both-p.direct
        mm=['both_minus_context','both_minus_direct']
        for panel,subset in [('PANEL',p),('OTHER_MARKERS',p[~p.gene.isin(['CLEC10A','CD1C'])])]:
            q=subset.groupby([k for k in base if k!='gene'],as_index=False)[mm].mean();q['gene']=panel;chunks.append(q)
        chunks.append(p[p.gene.isin(['CLEC10A','CD1C'])][base+mm])
    reps=pd.concat(chunks,ignore_index=True).groupby([k for k in base if k!='donor'],as_index=False)[mm].mean()
    reps.to_csv(out/'paired_mc_seed_repetitions.csv',index=False)
    reps.groupby([k for k in base if k not in ['donor','rep']])[mm].agg(['mean','std','count']).to_csv(out/'paired_mc_precision.csv')
    support=[k for k in a.columns if k.endswith('_valid_reps')]+['mc_count','mc_sd']
    a[keys+['donor','gene']+support].to_csv(out/'support.csv',index=False)
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),levels=len(levels),contrasts=len(contrasts),
        input_hashes={str(p.relative_to(root)):digest(p) for p in [folder/'scores.csv',folder/'SUMMARY.json',
            Path(__file__),Path(panels.__code__.co_filename),Path(interval.__code__.co_filename)]}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(p.parse_args().root)
