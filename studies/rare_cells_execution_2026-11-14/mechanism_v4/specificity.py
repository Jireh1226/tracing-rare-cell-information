"""Replay mechanism diagnostics on existing synthetic controls; no fitting."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import guard,digest,save,now
from run_synthetic import generated,known_geometries
from gate_audit import source_terms,factorial,summary_row


def evaluate(x,W,b,relu,mean,reference,identity):
    terms=source_terms(x,W,b,np.array([0]))
    p,interaction=factorial(terms['direct'],terms['context'],terms['bias'],
                           'relu' if relu else 'identity',mean@terms['cross_gram'])
    records=[]
    for subset in ['all','positive','zero']:
        use=np.ones(len(x),dtype=bool)
        if subset=='positive':use &= x[:,0]>0
        if subset=='zero':use &= x[:,0]==0
        if not use.any():records.append(identity|dict(subset=subset,n=0));continue
        result=summary_row(x[use,0],terms['direct'][use,0],terms['context'][use,0],
            terms['positive'][use,0],terms['negative'][use,0],terms['bias'][0],
            {k:v[use,0] for k,v in p.items()},interaction[use,0],reference)
        records.append(identity|dict(subset=subset)|result)
    return records


def run(root):
    out=root/'mechanism_v4/specificity';out.mkdir(exist_ok=True)
    if (out/'START.json').exists():raise RuntimeError('Preserve existing replay')
    old=root/'amendment_v2/synthetic';lock=json.loads((old/'lock.json').read_text())
    for name,path in [('run_synthetic.py',root/'amendment_v2/run_synthetic.py'),
                      ('study_core.py',root/'scripts/study_core.py')]:
        assert lock['sources'][name]==digest(path)
    paths=[HERE/'SPECIFICITY_SPEC.md',Path(__file__),HERE/'gate_audit.py',
           old/'lock.json',root/'amendment_v2/run_synthetic.py',root/'scripts/study_core.py']
    for s in range(5):
        for regime in ['independent','matched_marginals','correlated']:
            for model in ['linear','relu']:
                for c in ['high','low','weighted']:
                    paths.append(old/'fits'/f's{s}_{regime}_d8_{c}_{model}'/'checkpoint_0400.npz')
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    rows=[]
    for case in known_geometries():
        x=case['inputs'];W=case['W'];b=np.zeros(x.shape[1])
        rows+=evaluate(x,W,b,case['relu'],x.mean(0),x[:,0].mean(),dict(source='analytical',case=case['case']))
    for s in range(5):
        for regime in ['independent','matched_marginals','correlated']:
            data=generated(s,regime)
            for model in ['linear','relu']:
                for c in ['high','low','weighted']:
                    path=old/'fits'/f's{s}_{regime}_d8_{c}_{model}'/'checkpoint_0400.npz'
                    cp=np.load(path);train=data['low' if c=='weighted' else c].astype(float)
                    rows+=evaluate(data['test'].astype(float),cp['W'].astype(float),cp['b'].astype(float),
                        model=='relu',train.mean(0),.025,dict(source='trained',seed=s,regime=regime,model=model,condition=c))
    pd.DataFrame(rows).to_csv(out/'scores.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),saved_models=90,analytical_fixtures=5,
                                rows=len(rows),input_hashes=hashes))
    a=pd.DataFrame(rows)
    print(a[(a.source=='trained')&(a.model=='relu')&(a.subset=='positive')].groupby(['regime','condition'])[
        ['full_mse','self_mse','context_mse','prediction_interaction_abs']].mean().to_string())


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):run(guard(a.root))
