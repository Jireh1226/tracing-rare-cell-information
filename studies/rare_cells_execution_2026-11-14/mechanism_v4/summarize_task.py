"""Paired, equal-donor summaries of the fixed-readout code-transfer replay."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from summarize_followup import panel_seed
from summarize_gates import interval
from common import save,digest,now


def run(root):
    folder=root/'mechanism_v4/task_transfer_v2';out=folder/'summary';out.mkdir(exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Preserve completed summary')
    receipt=json.loads((folder/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    path=folder/'scores.csv';before=digest(path);a=pd.read_csv(path);assert len(a)==receipt['rows']
    keys=['seed','model','epoch','condition','decoder','source']
    assert not a.duplicated(keys+['donor','gene']).any()
    assert (a.groupby(['donor','gene']).n.nunique()==1).all()
    metrics=['mse','reference_mse','bias_squared','positive_mse','variation_gain','amplitude','zero_penalty','separation']
    a['skill']=1-a.mse/a.reference_mse;metrics+=['skill']
    for m in ['variation_gain','amplitude','zero_penalty','separation']:
        a[m+'_normalized']=a[m]/a.reference_mse;metrics.append(m+'_normalized')
    seeds=panel_seed(a,keys,metrics);seeds.to_csv(out/'seed_metrics.csv',index=False)
    levels=[];contrasts=[]
    z=seeds[seeds.gene.isin(['PANEL','CLEC10A','CD1C'])]
    for key,g in z.groupby(['model','epoch','condition','decoder','gene']):
        ident=dict(zip(['model','epoch','condition','decoder','gene'],key))
        for m in metrics:
            p=g.pivot(index='seed',columns='source',values=m).reindex(range(5))
            for source in p:levels.append(ident|dict(metric=m,source=source)|interval(p[source]))
            contrasts.append(ident|dict(metric=m,contrast='transferred minus factual')|interval(p.transferred-p.factual))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False)
    pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    assert before==digest(path)
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),rows=len(a),levels=len(levels),contrasts=len(contrasts),
        input_sha256=before,script_sha256=digest(__file__),scope='Paired five-seed intervals conditional on the same eight donors.'))
    print(pd.DataFrame(contrasts).query("model=='relu' and epoch==1600 and condition=='low' and metric=='skill'").to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(p.parse_args().root)
