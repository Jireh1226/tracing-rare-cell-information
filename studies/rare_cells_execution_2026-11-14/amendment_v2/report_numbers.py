"""Small, traceable tables for the scientific report; no model selection."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common import guard, now, save, digest
from integrate_results import ci, condition_contrasts


def contrasts(df, metric, keys):
    return condition_contrasts(df, metric, keys)


def main(root):
    a=root/'amendment_v2'
    final=json.loads((a/'integrated/SUMMARY.json').read_text())
    geo=pd.concat([pd.read_csv(a/f'analysis_{s}/geometry.csv') for s in ['original','zero']])
    ret=pd.concat([pd.read_csv(a/f'analysis_{s}/retention.csv') for s in ['original','zero']])
    geo['checkpoint']=geo.checkpoint.astype(str)
    ret['checkpoint']=ret.checkpoint.astype(str)
    output={'utc':now(),'integrated_sha256':digest(a/'integrated/SUMMARY.json')}
    # Every original panel gets equal fold weight within a seed.
    panel=geo.groupby(['model','width','checkpoint','condition','seed','fold']).D.mean().reset_index()
    output['panel_D']=contrasts(panel,'D',['model','width','checkpoint'])
    subset=geo[geo.target_dominated].groupby(['model','width','checkpoint','condition','seed','fold'])[
        ['D','leverage','restricted_D']].mean().reset_index()
    output['target_dominated_geometry']={m:contrasts(subset,m,['model','width','checkpoint']) for m in ['D','leverage','restricted_D']}
    output['target_gene_counts']=geo.groupby('fold').gene.nunique().to_dict()
    output['gene_fold_coverage']=geo.groupby('gene').fold.unique().apply(list).to_dict()
    output['target_dominated_genes']=geo[geo.target_dominated].groupby('fold').gene.unique().apply(list).to_dict()
    primary=ret[(ret.width==8)&(ret.checkpoint=='400')&(ret.gene.isin(['CLEC10A','CD1C','HLA-DRA']))]
    levels=[]
    for key,g in primary.groupby(['gene','model','condition']):
        levels.append(dict(zip(['gene','model','condition'],key))|ci(g.groupby('seed').retention.mean()))
    output['marker_retention_levels']=levels
    # Donors are not replications of a trained geometry. They do supply separate
    # held-out reconstruction errors; retain their directions individually.
    donor=[]
    for key,g in primary.groupby(['gene','model','donor']):
        p=g.groupby('condition').retention.mean()
        donor.append(dict(zip(['gene','model','donor'],key))|
            {'low_minus_high':p.low-p.high,'weighted_minus_low':p.weighted-p.low,'low_minus_zero':p.low-p.zero})
    output['marker_donor_directions']=donor
    output['marker_gene_contrasts']=[r for r in final['gene_retention'] if str(r['checkpoint'])=='400' and r['width']==8 and r['gene'] in ['CLEC10A','CD1C']]
    output['marker_exposure_interactions']=[r for r in final['exposure_by_model_interaction'] if str(r['checkpoint'])=='400' and r['gene'] in ['CLEC10A','CD1C']]
    output['primary_AP']=[r for r in final['classifier_AP'] if r['width']==8]
    output['primary_panel_retention']=[r for r in final['panel_retention'] if r['width']==8 and str(r['checkpoint'])=='400']
    refs=pd.read_csv(a/'integrated/retention_reference_seed_means.csv')
    output['reference_scores']=refs[(refs.width==8)&(refs.model=='relu')&(refs.gene.isin(['CLEC10A','CD1C']))].groupby(
        ['condition','population','gene'])[['original_skill','target_mean_skill','within_population_R2']].mean().reset_index().to_dict('records')
    frontier=pd.read_csv(a/'linear_frontier/donor_gene_errors.csv')
    output['linear_tradeoff']=frontier[(frontier.width==8)&(frontier.model=='relu')&(frontier.condition=='low')&
        (frontier.gene.isin(['CLEC10A','CD1C']))].groupby(['gene','population','decoder']).mse.mean().reset_index().to_dict('records')
    exp=pd.read_csv(a/'analysis_original/exposure.csv')
    output['gene_exposure']=exp[exp.gene.isin(['CLEC10A','CD1C'])].groupby(['condition','gene'])[
        ['detection','target_expressor_fraction']].mean().reset_index().to_dict('records')
    save(a/'REPORT_NUMBERS.json',output)
    print(json.dumps({'status':'complete','report_tables':list(output)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);args=p.parse_args();main(guard(args.root))
