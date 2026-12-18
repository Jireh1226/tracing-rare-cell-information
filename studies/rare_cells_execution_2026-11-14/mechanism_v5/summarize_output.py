"""Paired factorial effects; no choice based on which interval excludes zero."""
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


def contrasts(seeds,group,metrics):
    rows=[]
    for key,g in seeds.groupby(group):
        if not isinstance(key,tuple):key=(key,)
        ident=dict(zip(group,key))
        for metric in metrics:
            p=g.pivot(index='seed',columns=['m','c'],values=metric).reindex(range(5))
            assert set(p.columns)=={(0,0),(1,0),(0,1),(1,1)},(ident,metric)
            # An empty observed-positive stratum has no amplitude MSE. Preserve
            # its missing support; interval() refuses an incomplete five-seed CI.
            values={'marker_at_c0':p[1,0]-p[0,0],'marker_at_c1':p[1,1]-p[0,1],
                    'other_at_m0':p[0,1]-p[0,0],'other_at_m1':p[1,1]-p[1,0],
                    'whole_minus_uniform':p[1,1]-p[0,0],
                    'marker_minus_other':p[1,0]-p[0,1],
                    'interaction':p[1,1]-p[1,0]-p[0,1]+p[0,0]}
            for contrast,v in values.items():rows.append(ident|dict(metric=metric,contrast=contrast)|interval(v))
    return pd.DataFrame(rows)


def summarize(root):
    folder=HERE/'output_scores';out=folder/'summary';out.mkdir(exist_ok=True)
    assert (folder/'SUMMARY.json').exists() and not (out/'SUMMARY.json').exists()
    receipt=json.loads((folder/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    assert all(digest(folder/n)==h for n,h in receipt['output_hashes'].items())
    files=[folder/f'{n}.csv' for n in ['scores','marker_geometry','decoder','complement','population_support']]
    files += [folder/'SUMMARY.json',Path(panels.__code__.co_filename),Path(interval.__code__.co_filename)]
    for name in ['scores','decoder']:
        a=pd.read_csv(folder/f'{name}.csv')
        assert len(a)==receipt['score_rows' if name=='scores' else 'decoder_rows']
        keys=['seed','m','c']+(['readout_set','mode'] if name=='scores' else ['population'])
        assert not a.duplicated(keys+['donor','gene']).any()
        coverage=[set(map(tuple,g[[k for k in keys if k not in ['seed','m','c']]+['donor','gene']].to_numpy()))
                  for _,g in a.groupby(['seed','m','c'])]
        assert len(coverage)==20 and all(v==coverage[0] for v in coverage)
        support_keys=[k for k in keys if k not in ['m','c']]+['donor','gene']
        assert (a.groupby(support_keys)[['n','n_positive','n_zero']].nunique()==1).all().all()
        # Conditional means use the same nonempty biological strata in every
        # corner; save counts so their smaller support is visible.
        a[keys+['donor','gene','n','n_positive','n_zero']].to_csv(out/f'{name}_support.csv',index=False)
        a['skill']=1-a.mse/a.reference_mse
        metrics=['mse','reference_mse','skill','bias_squared','positive_mse','zero_mse','variation_gain','amplitude','zero_penalty','separation']
        for col in ['bias_squared','variation_gain','amplitude','zero_penalty','separation']:
            a[col+'_normalized']=a[col]/a.reference_mse;metrics.append(col+'_normalized')
        seeds=panels(a,keys,metrics,'donor');seeds.to_csv(out/f'{name}_seed_metrics.csv',index=False)
        z=seeds[seeds.gene.isin(['PANEL','OTHER_MARKERS','CLEC10A','CD1C'])]
        group=[k for k in keys if k not in ['seed','m','c']]+['gene']
        result=contrasts(z,group,metrics);result.to_csv(out/f'{name}_contrasts.csv',index=False)
        levels=[]
        for key,g in z.groupby([k for k in keys if k!='seed']+['gene']):
            ident=dict(zip([k for k in keys if k!='seed']+['gene'],key))
            for metric in metrics:levels.append(ident|dict(metric=metric)|interval(g.sort_values('seed')[metric]))
        pd.DataFrame(levels).to_csv(out/f'{name}_levels.csv',index=False)
        if name=='scores':
            # Does objective weighting affect own-input accessibility more than context?
            interactions=[]
            for metric in ['skill','variation_gain_normalized']:
                p=z.pivot(index=['seed','m','c','readout_set','gene'],columns='mode',values=metric).reset_index()
                p[metric+'_full_minus_context']=p.full-p.context
                interactions.append(contrasts(p,['readout_set','gene'],[metric+'_full_minus_context']))
            pd.concat(interactions).to_csv(out/'accessibility_interactions.csv',index=False)
    g=pd.read_csv(folder/'marker_geometry.csv');gm=['D','leverage','spectral_factor']
    gs=panels(g,['seed','m','c'],gm,'fold');gs.to_csv(out/'geometry_seed_metrics.csv',index=False)
    contrasts(gs,['gene'],gm).to_csv(out/'geometry_contrasts.csv',index=False)
    c=pd.read_csv(folder/'complement.csv');c['skill']=1-c.mse/c.reference_mse
    cs=c.groupby(['seed','m','c','population'],as_index=False)[['mse','reference_mse','skill']].mean()
    cs.to_csv(out/'complement_seed_metrics.csv',index=False)
    contrasts(cs,['population'],['mse','reference_mse','skill']).to_csv(out/'complement_contrasts.csv',index=False)
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),input_hashes={str(p.relative_to(root)):digest(p) for p in files},
        script_sha256=digest(__file__)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);summarize(p.parse_args().root)
