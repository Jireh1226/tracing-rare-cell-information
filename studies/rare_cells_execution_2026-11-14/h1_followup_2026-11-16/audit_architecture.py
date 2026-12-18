"""Summarize completed architecture controls; no new fitting or selection."""
import json
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import t

ROOT=Path('/work/rare-cell-study')
OUT=ROOT/'h1_followup_2026-11-16'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def interval(values):
    values=np.asarray(values,dtype=float)
    assert len(values)==5 and np.isfinite(values).all()
    mean=float(values.mean()); sd=float(values.std(ddof=1))
    half=float(t.ppf(.975,4)*sd/np.sqrt(5))
    return dict(mean=mean,sd=sd,lower=mean-half,upper=mean+half,n=5,
                values=values.tolist(),scope='Exploratory existing five-seed architecture audit')


def main():
    assert Path.cwd().resolve()==ROOT
    paths=[ROOT/'results/analysis_v1/RESULTS.json',ROOT/'results/width_selection_v1/SUMMARY.json',
           ROOT/'configs/TRAINING_LOCK.json',ROOT/'primary_resolution_2026-11-15/analysis/RESULTS.json']
    sources={str(p.relative_to(ROOT)):sha(p) for p in paths}
    records=json.loads(paths[0].read_text())['records']
    widths=json.loads(paths[1].read_text())
    assert widths['status']=='passed'
    index={(r['model'],r['width'],r['seed'],r['fold'],r['condition']):r for r in records}
    assert len(index)==len(records)==135
    arrays={}; estimates={}
    for model,width in [('relu',8),('relu',128),('linear',8)]:
        key=f'{model}_d{width}'; levels={}
        for condition in ['low','high','weighted']:
            levels[condition]=np.array([np.mean([index[model,width,seed,fold,condition]['geometry']['A']
                                               for fold in range(3)]) for seed in range(5)])
        arrays[key]=levels
        estimates[key]=dict(H1=interval(levels['low']-levels['high']),
            H2=interval(levels['weighted']-levels['low']),
            mean_levels={c:float(v.mean()) for c,v in levels.items()})
    width_interaction=(arrays['relu_d128']['low']-arrays['relu_d128']['high'])-(arrays['relu_d8']['low']-arrays['relu_d8']['high'])
    decoder_interaction=(arrays['relu_d8']['low']-arrays['relu_d8']['high'])-(arrays['linear_d8']['low']-arrays['linear_d8']['high'])
    counts=Counter((r['model'],r['width']) for r in records)
    result=dict(status='complete',new_fits=0,source_hashes=sources,
        original_main_fit_counts={f'{m}_d{d}':n for (m,d),n in counts.items()},
        selection=dict(candidates=[8,16,32,64,128],fits=45,
                       folds=[dict(fold=f['fold'],selected=f['selected_widths'],
                                   best_at_upper_boundary=f['best_at_upper_boundary']) for f in widths['folds']]),
        existing_five_seed_estimates=estimates,
        H1_width_interaction_d128_minus_d8=interval(width_interaction),
        H1_decoder_interaction_relu_minus_linear_d8=interval(decoder_interaction),
        limits=['No intermediate-width rarity contrasts', 'No depth, untied-weight, or other activation grid',
                'Fresh forty-seed precision batch covers ReLU width8 only',
                'Width-dependent scale of A limits interpretation of raw cross-width interaction',
                'No new primary claim or architecture selection from these observed outcomes'])
    for p in paths: assert sha(p)==sources[str(p.relative_to(ROOT))]
    with (OUT/'ARCHITECTURE_AUDIT.json').open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result))


if __name__=='__main__': main()
