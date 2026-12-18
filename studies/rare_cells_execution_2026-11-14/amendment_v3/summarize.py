"""Equal-donor summaries, paired seed intervals, and original-panel reporting."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import guard,digest,now,save


def interval(v):
    v=np.asarray(v,dtype=float)
    assert len(v)==5 and np.isfinite(v).all()
    h=t.ppf(.975,4)*v.std(ddof=1)/np.sqrt(5)
    return {'mean':float(v.mean()),'low':float(v.mean()-h),'high':float(v.mean()+h),'seeds':v.tolist()}


def main(root):
    out=root/'amendment_v3/summary';out.mkdir(exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Keep completed summary')
    tables=[];capacities=[];audits=[]
    for f in range(3):
        folder=root/f'amendment_v3/fold_{f}'
        assert json.loads((folder/'SUMMARY.json').read_text())['checkpoint_codes']==80
        tables.append(pd.read_csv(folder/'conditional.csv'))
        capacities.append(pd.read_csv(folder/'affine_capacity.csv'))
        audits+=json.loads((folder/'audit.json').read_text())
    c=pd.concat(tables,ignore_index=True);o=pd.concat(capacities,ignore_index=True)
    c['variation_gain']=2*c.covariance-c.prediction_variance
    c['variation_skill']=c.variation_gain/c.mean_mse
    c['bias_gain']=c.mean_mse-c.truth_variance-c.bias_squared
    np.testing.assert_allclose(c.mean_mse-c.mse,c.bias_gain+c.variation_gain,atol=1e-8)
    metrics=['mse','mean_mse','skill','bias_squared','prediction_variance','truth_variance','covariance',
             'variation_gain','variation_skill','bias_gain']
    keys=['seed','epoch','model','condition','decoder','subset']
    panel=c.groupby(keys+['donor'],as_index=False)[metrics].mean();panel['gene']='PANEL'
    g=pd.concat([c[keys+['donor','gene']+metrics],panel[keys+['donor','gene']+metrics]],ignore_index=True)
    seed=g.groupby(keys+['gene'],as_index=False)[metrics].mean()
    seed.to_csv(out/'conditional_seed_means.csv',index=False)
    g.to_csv(out/'conditional_donor_means.csv',index=False)
    levels=[];contrasts=[]
    for identity,rows in seed.groupby([k for k in keys if k!='seed']+['gene']):
        idict=dict(zip([k for k in keys if k!='seed']+['gene'],identity))
        for metric in metrics:
            levels.append(idict|{'metric':metric}|interval(rows.sort_values('seed')[metric]))
    for identity,rows in seed.groupby(['epoch','model','decoder','subset','gene']):
        idict=dict(zip(['epoch','model','decoder','subset','gene'],identity))
        for metric in metrics:
            pivot=rows.pivot(index='seed',columns='condition',values=metric)
            for a,b in [('low','zero'),('weighted','low'),('low','high')]:
                contrasts.append(idict|{'metric':metric,'contrast':a+' minus '+b}|interval(pivot[a]-pivot[b]))
    # Time dependence of each paired exposure contrast, never selecting an epoch.
    time_changes=[]
    for identity,rows in seed.groupby(['model','decoder','subset','gene']):
        idict=dict(zip(['model','decoder','subset','gene'],identity))
        for metric in metrics:
            pivot=rows.pivot(index='seed',columns=['condition','epoch'],values=metric)
            for a,b in [('low','zero'),('weighted','low'),('low','high')]:
                change=(pivot[a,400]-pivot[b,400])-(pivot[a,200]-pivot[b,200])
                time_changes.append(idict|{'metric':metric,'contrast':a+' minus '+b}|interval(change))
    # Oracle values have already given each test donor equal weight within fold.
    donor_counts={f:len(json.loads((root/f'data/processed/fold_{f}/manifest.json').read_text())['test_donors']) for f in range(3)}
    o['donor_weight']=o.fold.map(donor_counts)
    o['test_excess_target']=(o.heldout_target_mse-o.original_target_mse)/o.scale_target
    o['test_excess_background']=(o.heldout_background_mse-o.original_background_mse)/o.scale_background
    o['test_max_excess']=o[['test_excess_target','test_excess_background']].max(axis=1)
    okeys=['seed','epoch','model','condition','source']
    ometrics=['lower','upper','gap','test_excess_target','test_excess_background','test_max_excess']
    op=o.groupby(okeys+['fold'],as_index=False)[ometrics+['donor_weight']].mean();op['gene']='PANEL'
    og=pd.concat([o[okeys+['fold','gene','donor_weight']+ometrics],op[okeys+['fold','gene','donor_weight']+ometrics]])
    oracle_seed=[]
    for identity,rows in og.groupby(okeys+['gene']):
        oracle_seed.append(dict(zip(okeys+['gene'],identity))|
            {m:float(np.average(rows[m],weights=rows.donor_weight)) for m in ometrics})
    os=pd.DataFrame(oracle_seed);os.to_csv(out/'oracle_seed_means.csv',index=False)
    o.to_csv(out/'oracle_all_records.csv',index=False)
    oracle_levels=[]
    for identity,rows in os.groupby([k for k in okeys if k!='seed']+['gene']):
        for metric in ometrics:
            oracle_levels.append(dict(zip([k for k in okeys if k!='seed']+['gene'],identity))|
                {'metric':metric}|interval(rows.sort_values('seed')[metric]))
    failures=[]
    if o.gap.max()>1e-7:failures.append('duality gap')
    if o[o.model=='linear'].lower.max()>1e-7:failures.append('linear feasible case')
    np.testing.assert_allclose(c.mse,c.bias_squared+c.prediction_variance+c.truth_variance-2*c.covariance,atol=1e-8)
    assert not failures
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),levels=levels,contrasts=contrasts,
        time_changes=time_changes,oracle_levels=oracle_levels,checkpoint_codes=len(audits),
        max_duality_gap=float(o.gap.max()),max_linear_lower_bound=float(o[o.model=='linear'].lower.max()),
        spec_sha256=digest(root/'amendment_v3/SPEC.md'),script_sha256=digest(__file__),failures=failures))
    # A compact machine-readable selection for review; every marker remains above.
    select=lambda rows:[r for r in rows if r['gene'] in ['PANEL','CLEC10A','CD1C'] and
        r.get('subset','all_target')=='all_target' and r.get('metric') in ['skill','variation_skill','lower','test_max_excess']]
    save(out/'REVIEW_NUMBERS.json',dict(levels=select(levels),contrasts=select(contrasts),
        time_changes=select(time_changes),oracle=select(oracle_levels)))
    print(json.dumps({'status':'complete','checkpoint_codes':len(audits),'max_duality_gap':float(o.gap.max())}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(guard(a.root))
