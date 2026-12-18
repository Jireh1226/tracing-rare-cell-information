"""Descriptive scoring-donor omission, not leave-one-donor-out retraining."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import save,digest,now,guard


def influence(table):
    keys=['epoch','model','decoder','subset','gene']
    metrics=['mse','skill','variation_skill']
    contrasts=[];summaries=[]
    for identity,rows in table.groupby(keys):
        ident=dict(zip(keys,identity))
        for metric in metrics:
            p=rows.pivot(index=['seed','donor'],columns='condition',values=metric)
            for a,b in [('low','zero'),('weighted','low'),('low','high')]:
                delta=p[a]-p[b]
                assert delta.notna().all()
                donor=delta.groupby('donor').mean()
                assert (delta.groupby('donor').size()==5).all()
                point=float(donor.mean())
                omitted={str(d):float(donor.drop(d).mean()) for d in donor.index} if len(donor)>1 else {}
                meta=ident|dict(metric=metric,contrast=a+' minus '+b)
                summaries.append(meta|dict(mean=point,n_donors=len(donor),positive_donors=int((donor>0).sum()),
                    negative_donors=int((donor<0).sum()),min_donor=float(donor.min()),max_donor=float(donor.max()),
                    omitted_donor_means=omitted,
                    min_omission=min(omitted.values()) if omitted else None,
                    max_omission=max(omitted.values()) if omitted else None))
                for d,v in donor.items():contrasts.append(meta|dict(donor=d,value=float(v)))
    return contrasts,summaries


def main(root,source):
    out=HERE/f'donor_influence_{source}';out.mkdir(exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Keep completed influence analysis')
    if source=='fixed':
        path=HERE/'summary/conditional_donor_means.csv';table=pd.read_csv(path)
    else:
        path=HERE/'temporal/analysis_v2/conditional.csv';raw=pd.read_csv(path)
        keys=['seed','epoch','model','condition','decoder','subset','donor']
        panel=raw.groupby(keys,as_index=False)[['mse','skill','variation_skill']].mean();panel['gene']='PANEL'
        table=pd.concat([raw[keys+['gene','mse','skill','variation_skill']],panel],ignore_index=True)
    contrasts,summaries=influence(table)
    pd.DataFrame(contrasts).to_csv(out/'donor_contrasts.csv',index=False)
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),summaries=summaries,
        input_sha256=digest(path),script_sha256=digest(__file__),
        scope='Saved-prediction influence only; no retraining or population inference.'))
    save(out/'REVIEW_NUMBERS.json',[r for r in summaries if r['gene'] in ['PANEL','CLEC10A','CD1C'] and
        r['model']=='relu' and r['subset']=='all_target' and r['metric']=='variation_skill' and
        r['decoder'] in ['original','conditional_affine','scalar_calibrated']])
    print(json.dumps({'status':'complete','contrasts':len(summaries),'donor_rows':len(contrasts)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',choices=['fixed','temporal'],default='fixed');a=p.parse_args();main(guard(a.root),a.source)
