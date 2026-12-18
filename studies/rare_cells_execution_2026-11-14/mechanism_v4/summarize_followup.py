"""Paired summaries of context, source swaps and code correspondence."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import digest,save,now
from summarize_gates import interval


def panel_seed(frame,keys,metrics):
    panel=frame.groupby(keys+['donor'],as_index=False)[metrics].mean();panel['gene']='PANEL'
    return pd.concat([frame[keys+['donor','gene']+metrics],panel],ignore_index=True).groupby(keys+['gene'],as_index=False)[metrics].mean()


def summarize(root,stage):
    folder=root/'mechanism_v4'/stage
    receipt=json.loads((folder/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    path=folder/'scores.csv';a=pd.read_csv(path)
    hashes={str(path.relative_to(root)):digest(path),str((folder/'SUMMARY.json').relative_to(root)):digest(folder/'SUMMARY.json')}
    assert len(a)==receipt['rows']
    out=folder/'summary';out.mkdir(exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Preserve completed summary')
    contrast=[];levels=[]
    if stage=='context':
        keys=['seed','model','epoch','condition','decoder']
        assert not a.duplicated(keys+['donor','gene']).any()
        assert (a.groupby(['donor','gene']).n.nunique()==1).all()
        assert (a.reference_mse>0).all()
        metrics=['mse','reference_mse','bias_squared','positive_mse','variation_gain','amplitude','zero_penalty','separation']
        a['skill']=1-a.mse/a.reference_mse;metrics+=['skill']
        for m in ['variation_gain','amplitude','zero_penalty','separation']:
            a[m+'_normalized']=a[m]/a.reference_mse;metrics.append(m+'_normalized')
        seeds=panel_seed(a,keys,metrics);seeds.to_csv(out/'seed_metrics.csv',index=False)
        z=seeds[seeds.gene.isin(['PANEL','CLEC10A','CD1C'])]
        for key,g in z.groupby(['model','epoch','condition','gene']):
            ident=dict(zip(['model','epoch','condition','gene'],key))
            for metric in metrics:
                p=g.pivot(index='seed',columns='decoder',values=metric).reindex(range(5))
                for first,second in [('context','mean'),('technical_context','technical'),('technical_context','context')]:
                    contrast.append(ident|dict(metric=metric,contrast=first+' minus '+second)|interval(p[first]-p[second]))
                for decoder in p:
                    levels.append(ident|dict(metric=metric,decoder=decoder)|interval(p[decoder]))
        npth=folder/'null_scores.csv';null=pd.read_csv(npth)
        hashes[str(npth.relative_to(root))]=digest(npth)
        assert len(null)==receipt['null_rows'] and not null.duplicated(['seed','model','epoch','condition','repeat','donor','gene']).any()
        assert (null.groupby(['seed','model','epoch','condition','donor','gene']).repeat.nunique()==20).all()
        fact=a[(a.model=='relu')&(a.epoch==1600)&(a.condition.isin(['low','weighted']))&(a.decoder=='technical_context')]
        pairs=null.merge(fact,on=['fold','seed','model','epoch','condition','donor','gene'],suffixes=('_null','_factual'),validate='many_to_one')
        for m in ['mse','variation_gain','amplitude','zero_penalty','separation']:
            pairs[m+'_difference']=pairs[m+'_null']-pairs[m+'_factual']
        nmetrics=[m+'_difference' for m in ['mse','variation_gain','amplitude','zero_penalty','separation']]+['moved_fraction','mobile_fraction']
        donor=pairs.groupby(['seed','model','epoch','condition','donor','gene'],as_index=False)[nmetrics].mean()
        ns=panel_seed(donor,['seed','model','epoch','condition'],nmetrics);ns.to_csv(out/'null_seed_metrics.csv',index=False)
        for key,g in ns[ns.gene.isin(['PANEL','CLEC10A','CD1C'])].groupby(['model','epoch','condition','gene']):
            ident=dict(zip(['model','epoch','condition','gene'],key))
            for m in nmetrics:contrast.append(ident|dict(metric=m,contrast='transplanted minus factual')|interval(g.sort_values('seed')[m]))
    elif stage=='swaps':
        keys=['seed','epoch','population','subset']
        assert not a.duplicated(keys+['donor','gene']).any()
        a=a[a.n>0].copy()
        metrics=[c for c in a if c.endswith('_mse') or c.endswith('_shapley') or '_edge_' in c or c.endswith('_gain')]
        np.testing.assert_allclose(a.direct_shapley+a.context_shapley+a.bias_shapley,a.total_gain,atol=1e-9)
        seeds=panel_seed(a,keys,metrics);seeds.to_csv(out/'seed_metrics.csv',index=False)
        for key,g in seeds[seeds.gene.isin(['PANEL','CLEC10A','CD1C'])].groupby(['epoch','population','subset','gene']):
            ident=dict(zip(['epoch','population','subset','gene'],key))
            for m in metrics:levels.append(ident|dict(metric=m)|interval(g.sort_values('seed')[m]))
    elif stage=='on_data':
        keys=['seed','model','epoch','condition','population','direction']
        assert not a.duplicated(keys+['donor']).any()
        metrics=['mse','mean_reference','variance','skill_train_mean','r2_within_group']
        seeds=a.groupby(keys,as_index=False)[metrics].mean();seeds.to_csv(out/'seed_metrics.csv',index=False)
        for key,g in seeds.groupby([k for k in keys if k!='seed']):
            ident=dict(zip([k for k in keys if k!='seed'],key))
            for m in metrics:levels.append(ident|dict(metric=m)|interval(g.sort_values('seed')[m]))
        pathc=folder/'canonical_correlations.csv';c=pd.read_csv(pathc)
        hashes[str(pathc.relative_to(root))]=digest(pathc)
        ck=['seed','model','epoch','condition','population','mode']
        assert not c.duplicated(ck+['donor']).any()
        cs=c.groupby(ck,as_index=False)[['train_correlation','heldout_correlation']].mean()
        cs.to_csv(out/'seed_canonical_correlations.csv',index=False)
        for key,g in cs.groupby([k for k in ck if k!='seed']):
            ident=dict(zip([k for k in ck if k!='seed'],key))
            for m in ['train_correlation','heldout_correlation']:levels.append(ident|dict(metric=m)|interval(g.sort_values('seed')[m]))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False)
    pd.DataFrame(contrast).to_csv(out/'contrasts.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),input_hashes=hashes,
        script_sha256=digest(__file__),interval_function_sha256=digest(HERE/'summarize_gates.py'),
        levels=len(levels),contrasts=len(contrast),scope='Exploratory paired-seed intervals, conditional on eight donors.'))
    if stage=='context':print(seeds[(seeds.model=='relu')&(seeds.epoch==1600)&seeds.gene.isin(['PANEL','CLEC10A','CD1C'])].groupby(['condition','gene','decoder'])[['skill','variation_gain_normalized','amplitude_normalized','separation_normalized']].mean().to_string())
    if stage=='swaps':print(seeds[(seeds.epoch==1600)&(seeds.population=='cDC2')&(seeds.subset=='all')&seeds.gene.isin(['PANEL','CLEC10A','CD1C'])].groupby('gene')[['total_gain','direct_shapley','context_shapley','bias_shapley']].mean().to_string())
    if stage=='on_data':print(seeds[(seeds.model=='relu')&(seeds.epoch==1600)&(seeds.condition=='low')].groupby(['population','direction'])[['skill_train_mean','r2_within_group']].mean().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('stage',choices=['context','swaps','on_data']);a=p.parse_args()
    summarize(a.root,a.stage)
