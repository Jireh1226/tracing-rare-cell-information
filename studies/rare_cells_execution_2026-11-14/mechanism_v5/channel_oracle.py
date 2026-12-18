import argparse
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from run_channels import model_entries
from readout_geometry import basis
from summarize_readouts import panels,interval
from common import guard,save,digest,now


def oracle(z,y,q):
    z=np.asarray(z,float);y=np.asarray(y,float);q=np.asarray(q,float)
    variance=float(np.var(y));alpha=float(np.linalg.norm(q))
    if alpha==0:return dict(oracle_r2=0. if variance>0 else np.nan,signal_variance=0.,residual_context_variance=0.,marker_variance=variance,rank=0)
    v=q/alpha;c=z-y[:,None]*q;c=c-c.mean(0);t=c@v;u=c-t[:,None]*v
    coef,_,rank,s=np.linalg.lstsq(u,t,rcond=None);residual=t-u@coef
    tau=float(np.square(residual).mean());signal=alpha**2*variance
    return dict(oracle_r2=float(signal/(signal+tau)) if variance>0 else np.nan,
        signal_variance=signal,residual_context_variance=tau,marker_variance=variance,rank=int(rank))


def run(root):
    out=HERE/'channel_oracle';out.mkdir(exist_ok=True);assert not (out/'START.json').exists()
    models=model_entries(root);paths=[Path(__file__),HERE/'CHANNEL_ORACLE_SPEC.md',Path(model_entries.__code__.co_filename),
        Path(basis.__code__.co_filename),Path(panels.__code__.co_filename),Path(interval.__code__.co_filename),
        root/'data/raw/hca_observations.csv.gz']+[root/m['checkpoint'] for m in models]
    for f in range(3):
        d=root/f'data/processed/fold_{f}';paths += [d/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
    hashes={str(p.relative_to(root)):digest(p) for p in paths};save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False);labels=obs.AuthorCellType.to_numpy();donors=obs.donor_id.to_numpy();rows=[]
    for f in range(3):
        d=root/f'data/processed/fold_{f}';x=sparse.load_npz(d/'expression_log1p.npz').astype(float);part=np.load(d/'partitions.npz')
        tt=part['test'][labels[part['test']]=='cDC2'];meta=json.loads((d/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        genes=pd.read_csv(d/'genes.csv',index_col=0);y=x[tt][:,markers].toarray()
        for a in [m for m in models if m['fold']==f]:
            Q=basis(np.load(root/a['checkpoint'])['W'].astype(float));z=np.asarray(x[tt]@Q.T)
            ident={k:a[k] for k in ['fold','seed','encoder','condition','epoch']}
            for donor in meta['test_donors']:
                use=donors[tt]==donor
                for j,k in enumerate(markers):rows.append(ident|dict(donor=donor,gene=str(genes.gene_symbols.iloc[k]))|oracle(z[use],y[use,j],Q[:,k]))
    raw=pd.DataFrame(rows);raw.to_csv(out/'scores.csv',index=False)
    keys=['seed','encoder','condition','epoch'];metrics=['oracle_r2','signal_variance','residual_context_variance','marker_variance']
    seeds=panels(raw,keys,metrics,'donor');seeds.to_csv(out/'seed_metrics.csv',index=False);levels=[];contrasts=[]
    z=seeds[seeds.gene.isin(['PANEL','OTHER_MARKERS','CLEC10A','CD1C'])]
    for key,g in z.groupby(keys[1:]+['gene']):
        for m in metrics:levels.append(dict(zip(keys[1:]+['gene'],key))|dict(metric=m)|interval(g.sort_values('seed')[m]))
    for key,g in z.groupby(['encoder','epoch','gene']):
        ident=dict(zip(['encoder','epoch','gene'],key));p=g.pivot(index='seed',columns='condition',values='oracle_r2').reindex(range(5))
        effects={'weighted minus low':p.weighted-p.low} if ident['encoder']!='factorial' else {
            'whole minus uniform':p.m1_c1-p.m0_c0,'marker_at_c0':p.m1_c0-p.m0_c0,'other_at_m0':p.m0_c1-p.m0_c0,
            'interaction':p.m1_c1-p.m1_c0-p.m0_c1+p.m0_c0}
        for name,values in effects.items():contrasts.append(ident|dict(contrast=name)|interval(values))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False);pd.DataFrame(contrasts).to_csv(out/'contrasts.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),rows=len(rows),input_hashes=hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
