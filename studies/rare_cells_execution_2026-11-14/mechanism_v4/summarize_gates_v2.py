"""Summarize all specified gate/source cases, keeping fixed donor weighting."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import save,digest,now

KEY=['seed','model','transform','epoch','condition','population','subset']
METRICS=['full_mse','self_mse','context_mse','bias_mse','no_bias_mse','mean_context_mse',
 'reference_mse','context_error_benefit','direct_error_benefit','context_mean_error_benefit',
 'bias_error_benefit','direct_mean','context_mean','context_positive_mean',
 'context_negative_mean','cancellation_mean','bias','gate_open','context_gate_open',
 'self_closed_full_open','self_open_full_closed','context_closed_full_open',
 'positive_context_closed','positive_context_open','positive_target_context_open',
 'zero_positive_context_nonnegative_bias',
 'prediction_interaction_mean','prediction_interaction_abs','prediction_interaction_share',
 'loss_interaction','context_covariance','context_variance',
 'full_variation_gain','self_variation_gain','context_variation_gain',
 'full_amplitude','self_amplitude','context_amplitude',
 'full_separation','self_separation','context_separation',
 'full_zero_penalty','self_zero_penalty','context_zero_penalty',
 'full_bias_squared','self_bias_squared','context_bias_squared']


def interval(values):
    x=np.asarray(values,dtype=float)
    if len(x)!=5 or not np.isfinite(x).all():
        return dict(mean=None,low=None,high=None,n=int(np.isfinite(x).sum()))
    h=t.ppf(.975,4)*x.std(ddof=1)/np.sqrt(5)
    return dict(mean=float(x.mean()),low=float(x.mean()-h),high=float(x.mean()+h),n=5)


def summarize(root):
    tables=[];hashes={}
    for f in range(3):
        path=root/f'mechanism_v4/fold_{f}/donor_gates.csv'
        hashes[str(path.relative_to(root))]=digest(path)
        receipt=root/f'mechanism_v4/fold_{f}/SUMMARY.json'
        status=json.loads(receipt.read_text())
        assert status['status']=='complete' and status['output_sha256']==digest(path)
        hashes[str(receipt.relative_to(root))]=digest(receipt)
        meta_path=root/f'data/processed/fold_{f}/manifest.json'
        genes_path=root/f'data/processed/fold_{f}/genes.csv'
        for p in [meta_path,genes_path]: hashes[str(p.relative_to(root))]=digest(p)
        meta=json.loads(meta_path.read_text())
        genes=pd.read_csv(genes_path,index_col=0)
        expected_genes=set(genes.gene_symbols.iloc[meta['panel_local']['cDC2']])
        frame=pd.read_csv(path)
        assert len(frame)==status['rows'] and set(frame.fold)=={f}
        for key,g in frame.groupby(['seed','model','epoch','condition','transform']):
            assert set(g.donor)==set(meta['test_donors']) and set(g.gene)==expected_genes
            assert len(g)==len(meta['test_donors'])*len(expected_genes)*3*3
            assert not g.duplicated(['donor','gene','population','subset']).any()
            assert set(g.population)=={'cDC2','Pre-cDC','other'}
            assert set(g.subset)=={'all','positive','zero'}
        expected={(s,m,e,c,tr) for s in range(5) for c in ['high','low','weighted','zero']
                  for e in [400,1600] for m in (['relu','linear'] if e==400 else ['relu'])
                  for tr in (['identity','relu'] if m=='linear' else ['relu'])}
        assert set(map(tuple,frame[['seed','model','epoch','condition','transform']].drop_duplicates().to_numpy()))==expected
        tables.append(frame)
    a=pd.concat(tables,ignore_index=True)
    ids=KEY+['donor','gene']
    assert not a.duplicated(ids).any()
    assert set(a.donor.unique()) and len(a.donor.unique())==8
    assert (a.groupby(['donor','gene','population','subset']).n.nunique()==1).all()
    # Means skip truly empty strata, whose counts remain in support.csv.
    support=a.groupby(KEY,as_index=False).agg(rows=('n','size'),nonempty=('n',lambda x:int((x>0).sum())),
       small=('n',lambda x:int(((x>0)&(x<5)).sum())),total_cells_gene_pairs=('n','sum'))
    support_detail=a[KEY+['fold','donor','gene','n','n_positive','n_zero']].copy()
    counts=a.pivot(index=[k for k in KEY if k!='subset']+['donor','gene'],columns='subset',values='n')
    np.testing.assert_array_equal(counts['all'],counts['positive']+counts['zero'])
    a=a[a.n>0].copy()
    panels=a.groupby(KEY+['donor'],as_index=False)[METRICS].mean();panels['gene']='PANEL'
    seeds=pd.concat([a[ids+METRICS],panels[ids+METRICS]]).groupby(KEY+['gene'],as_index=False)[METRICS].mean()
    out=root/'mechanism_v4/summary_v2'
    out.mkdir(exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Preserve existing summary')
    seeds.to_csv(out/'seed_metrics.csv',index=False)
    support.to_csv(out/'support.csv',index=False)
    support_detail.to_csv(out/'support_by_stratum.csv',index=False)
    selected=seeds[seeds.gene.isin(['PANEL','CLEC10A','CD1C'])]
    levels=[];contrasts=[]
    for key,g in selected.groupby([k for k in KEY if k!='seed']+['gene']):
        identity=dict(zip([k for k in KEY if k!='seed']+['gene'],key))
        for metric in METRICS:
            levels.append(identity|dict(metric=metric)|interval(g.sort_values('seed')[metric]))
    for key,g in selected.groupby(['model','transform','epoch','population','subset','gene']):
        identity=dict(zip(['model','transform','epoch','population','subset','gene'],key))
        for metric in METRICS:
            p=g.pivot(index='seed',columns='condition',values=metric).reindex(range(5))
            for first,second in [('weighted','low'),('low','high'),('low','zero')]:
                contrasts.append(identity|dict(metric=metric,contrast=first+' minus '+second)|
                                 interval(p[first]-p[second]))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    # State matched-checkpoint comparator differences, not a duration-matched 1600 control.
    compared=[]
    early=selected[(selected.epoch==400)&(selected['transform']=='relu')]
    for key,g in early.groupby(['condition','population','subset','gene']):
        identity=dict(zip(['condition','population','subset','gene'],key))
        for metric in METRICS:
            p=g.pivot(index='seed',columns='model',values=metric).reindex(range(5))
            compared.append(identity|dict(metric=metric,contrast='trained ReLU minus clipped linear')|
                            interval(p.relu-p.linear))
    assert len(compared)==4*3*3*3*len(METRICS)
    pd.DataFrame(compared).to_csv(out/'matched_model_contrasts.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),input_hashes=hashes,
        rows=len(a),seed_rows=len(seeds),levels=len(levels),contrasts=len(contrasts),
        scope='Exploratory; equal marker within donor, equal donor, paired seeds conditional on eight donors.',
        script_sha256=digest(__file__)))
    for gene in ['PANEL','CLEC10A','CD1C']:
        for epoch in [400,1600]:
            z=selected[(selected.model=='relu')&(selected.epoch==epoch)&
                       (selected.gene==gene)&(selected.population=='cDC2')&(selected.subset=='all')]
            print(gene,epoch,z.groupby('condition')[['full_mse','self_mse','context_mse',
                  'reference_mse','full_variation_gain','context_variation_gain','prediction_interaction_abs']].mean().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    summarize(p.parse_args().root)

