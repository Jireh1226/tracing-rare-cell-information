import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mechanism_v4'))
from summarize_gates import interval
from common import save,digest,now
from readout_geometry import split_change


def panels(frame,keys,metrics,unit):
    groups=[frame]
    for name,sub in [('PANEL',frame),('OTHER_MARKERS',frame[~frame.gene.isin(['CLEC10A','CD1C'])])]:
        p=sub.groupby(keys+[unit],as_index=False)[metrics].mean();p['gene']=name;groups.append(p)
    return pd.concat(groups,ignore_index=True).groupby(keys+['gene'],as_index=False)[metrics].mean()


def run(root):
    folder=HERE/'readouts';out=folder/'summary';out.mkdir(exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Preserve summary')
    receipt=json.loads((folder/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    a=pd.read_csv(folder/'scores.csv');assert len(a)==receipt['score_rows']
    keys=['seed','encoder','condition','epoch','readout_set','mode']
    assert not a.duplicated(keys+['donor','gene']).any() and (a.reference_mse>0).all()
    metrics=['mse','reference_mse','bias_squared','positive_mse','variation_gain','amplitude','zero_penalty','separation']
    a['skill']=1-a.mse/a.reference_mse;metrics+=['skill']
    for m in ['bias_squared','variation_gain','amplitude','zero_penalty','separation']:
        a[m+'_normalized']=a[m]/a.reference_mse;metrics.append(m+'_normalized')
    seeds=panels(a,keys,metrics,'donor');seeds.to_csv(out/'seed_metrics.csv',index=False)
    z=seeds[seeds.gene.isin(['PANEL','OTHER_MARKERS','CLEC10A','CD1C'])];levels=[];contrasts=[]
    for key,g in z.groupby(keys[1:]+['gene']):
        ident=dict(zip(keys[1:]+['gene'],key))
        for m in metrics:levels.append(ident|dict(metric=m)|interval(g.sort_values('seed')[m]))
    for key,g in z[z.condition!='reference'].groupby(['encoder','epoch','readout_set','mode','gene']):
        ident=dict(zip(['encoder','epoch','readout_set','mode','gene'],key))
        for m in metrics:
            p=g.pivot(index='seed',columns='condition',values=m).reindex(range(5))
            for first,second in [('weighted','low'),('low','high'),('low','zero'),('weighted','high')]:
                contrasts.append(ident|dict(metric=m,contrast=first+' minus '+second)|interval(p[first]-p[second]))
    match=['seed','condition','readout_set','mode','gene']
    pca=z[z.encoder=='pca'][match+metrics]
    for enc in ['relu','linear']:
        for epoch in sorted(z[z.encoder==enc].epoch.unique()):
            q=z[(z.encoder==enc)&(z.epoch==epoch)].merge(pca,on=match,suffixes=('_ae','_pca'),validate='one_to_one')
            for key,g in q.groupby(match[1:]):
                ident=dict(zip(match[1:],key))|dict(encoder=enc,epoch=epoch)
                for m in metrics:contrasts.append(ident|dict(metric=m,contrast=enc+' minus pca')|interval(g.sort_values('seed')[m+'_ae']-g.sort_values('seed')[m+'_pca']))
    for key,g in z.groupby(['encoder','epoch','condition','readout_set','gene']):
        ident=dict(zip(['encoder','epoch','condition','readout_set','gene'],key))
        for m in metrics:
            p=g.pivot(index='seed',columns='mode',values=m).reindex(range(5))
            contrasts.append(ident|dict(metric=m,contrast='context minus full')|interval(p.context-p.full))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    geom=pd.read_csv(folder/'marker_geometry.csv');gkeys=['seed','encoder','condition','epoch'];gm=['D','leverage','spectral_factor']
    gs=panels(geom,gkeys,gm,'fold');gs.to_csv(out/'geometry_seed_metrics.csv',index=False)
    # Apply product decomposition per gene/fold BEFORE any averaging.
    pieces=[]
    for enc,epoch in geom[['encoder','epoch']].drop_duplicates().itertuples(index=False,name=None):
        source=geom[(geom.encoder==enc)&(geom.epoch==epoch)]
        if enc=='untrained':continue
        for first,second in [('weighted','low'),('low','high'),('low','zero')]:
            m=source[source.condition==first].merge(source[source.condition==second],on=['fold','seed','gene'],suffixes=('_1','_0'),validate='one_to_one')
            alloc,spec=split_change(m.leverage_0,m.spectral_factor_0,m.leverage_1,m.spectral_factor_1)
            q=m[['fold','seed','gene']].copy();q['encoder']=enc;q['epoch']=epoch;q['contrast']=first+' minus '+second
            q['allocation_component']=alloc;q['spectral_component']=spec;q['D_change']=m.D_1-m.D_0;pieces.append(q)
    for condition in ['high','low','weighted','zero']:
        source=geom[(geom.encoder=='relu')&(geom.condition==condition)]
        m=source[source.epoch==1600].merge(source[source.epoch==400],on=['fold','seed','gene'],suffixes=('_1','_0'),validate='one_to_one')
        alloc,spec=split_change(m.leverage_0,m.spectral_factor_0,m.leverage_1,m.spectral_factor_1)
        q=m[['fold','seed','gene']].copy();q['encoder']='relu';q['epoch']=1600;q['contrast']='1600 minus 400 '+condition
        q['allocation_component']=alloc;q['spectral_component']=spec;q['D_change']=m.D_1-m.D_0;pieces.append(q)
    d=pd.concat(pieces,ignore_index=True);d.to_csv(out/'geometry_change_by_gene.csv',index=False)
    ds=panels(d,['seed','encoder','epoch','contrast'],['allocation_component','spectral_component','D_change'],'fold')
    ds.to_csv(out/'geometry_change_seed_metrics.csv',index=False);intervals=[]
    for key,g in ds.groupby(['encoder','epoch','contrast','gene']):
        ident=dict(zip(['encoder','epoch','contrast','gene'],key))
        for m in ['allocation_component','spectral_component','D_change']:intervals.append(ident|dict(metric=m)|interval(g.sort_values('seed')[m]))
    pd.DataFrame(intervals).to_csv(out/'geometry_change_intervals.csv',index=False)
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),readout_levels=len(levels),readout_contrasts=len(contrasts),
        geometry_intervals=len(intervals),input_hashes={str(p.relative_to(root)):digest(p) for p in [folder/'scores.csv',folder/'marker_geometry.csv',folder/'SUMMARY.json']},script_sha256=digest(__file__)))
    print(pd.DataFrame(contrasts).query("encoder=='relu' and epoch==1600 and gene=='PANEL' and metric=='skill' and mode=='context'").to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(p.parse_args().root)
