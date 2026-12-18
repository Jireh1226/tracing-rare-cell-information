"""Exact observed-positive/zero decomposition of useful prediction variation."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import guard,save,digest,now


def components(y,p):
    y=np.asarray(y,dtype=float).ravel();p=np.asarray(p,dtype=float).ravel()
    assert len(y)==len(p) and len(y)>0 and (y>=0).all()
    pos=y>0;pi=float(pos.mean());n1=int(pos.sum());n0=len(y)-n1
    cov=float(np.mean((y-y.mean())*(p-p.mean())))
    total=2*cov-float(p.var())
    amplitude=zero=separation=0.
    if n1:
        yy,pp=y[pos],p[pos]
        amplitude=pi*(2*np.mean((yy-yy.mean())*(pp-pp.mean()))-pp.var())
    if n0:zero=-(1-pi)*p[~pos].var()
    if n1 and n0:
        delta=p[pos].mean()-p[~pos].mean()
        separation=pi*(1-pi)*(2*y[pos].mean()*delta-delta**2)
    error=abs(total-amplitude-zero-separation)
    assert error<1e-9*(1+abs(total))
    return dict(variation_gain=total,amplitude=float(amplitude),zero_penalty=float(zero),
        separation=float(separation),identity_error=float(error),n_positive=n1,n_zero=n0,
        low_support=bool((0<n1<5) or (0<n0<5)),positive_share=pi)


def run(root,source):
    out=HERE/f'expression_components_{source}';out.mkdir(exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Keep completed component analysis')
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    records=[];input_hashes={};saved=[]
    if source=='fixed':
        for f in range(3):
            base=HERE/f'fold_{f}'
            for a in json.loads((base/'audit.json').read_text()):
                name=f"f{f}_s{a['seed']}_{a['condition']}_{a['model']}_e{a['epoch']}"
                saved.append(a|dict(coefficients=str((base/'coefficients'/f'{name}.npz').relative_to(root))))
    else:
        meta=json.loads((HERE/'temporal/SUMMARY.json').read_text())
        assert meta['status']=='complete'
        for a in meta['fits']:
            for epoch in [800,1600]:
                cf=HERE/'temporal/analysis_v2/coefficients'/f"f{a['fold']}_s{a['seed']}_{a['condition']}_e{epoch}.npz"
                saved.append(a|dict(epoch=epoch,checkpoint=f"{a['run']}/checkpoint_{epoch:04d}.npz",
                    coefficients=str(cf.relative_to(root))))
    for f in range(3):
        folder=root/f'data/processed/fold_{f}';x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        parts=np.load(folder/'partitions.npz');test=parts['test'][labels[parts['test']]=='cDC2']
        genes=pd.read_csv(folder/'genes.csv',index_col=0)
        for a in [a for a in saved if a['fold']==f]:
            cp,cf=root/a['checkpoint'],root/a['coefficients']
            input_hashes[str(cp.relative_to(root))]=digest(cp);input_hashes[str(cf.relative_to(root))]=digest(cf)
            raw=np.load(cp);c=np.load(cf);W,b=raw['W'].astype(float),raw['b'].astype(float)
            markers=c['markers'];truth=x[test][:,markers].toarray();z=x[test]@W.T
            pred=z@W[:,markers]+b[markers]
            if a['model']=='relu':pred=np.maximum(pred,0)
            affine=z@c['coef']+c['intercept']
            predictions=dict(original=pred,conditional_affine=affine,conditional_clipped=np.maximum(affine,0),
                scalar_calibrated=pred*c['scalar_coef']+c['scalar_bias'],mean=np.broadcast_to(c['mean'],truth.shape))
            ident={k:a[k] for k in ['fold','seed','epoch','model','condition']}
            for donor in np.unique(donors[test]):
                use=donors[test]==donor
                for j,k in enumerate(markers):
                    y=truth[use,j];reference=float(np.square(y-c['mean'][j]).mean())
                    for decoder,values in predictions.items():
                        v=components(y,values[use,j])
                        normalized={name+'_normalized':v[name]/reference if reference>0 else None
                                    for name in ['variation_gain','amplitude','zero_penalty','separation']}
                        records.append(ident|dict(donor=donor,gene=str(genes.gene_symbols.iloc[k]),
                            decoder=decoder,reference_mse=reference,**v,**normalized))
    table=pd.DataFrame(records);table.to_csv(out/'donor_components.csv',index=False)
    metrics=['variation_gain','amplitude','zero_penalty','separation',
             'variation_gain_normalized','amplitude_normalized','zero_penalty_normalized','separation_normalized']
    keys=['seed','epoch','model','condition','decoder']
    panel=table.groupby(keys+['donor'],as_index=False)[metrics].mean();panel['gene']='PANEL'
    both=pd.concat([table[keys+['donor','gene']+metrics],panel[keys+['donor','gene']+metrics]])
    seeds=both.groupby(keys+['gene'],as_index=False)[metrics].mean();seeds.to_csv(out/'seed_components.csv',index=False)
    if source=='fixed':
        old=pd.read_csv(HERE/'summary/conditional_seed_means.csv');old=old[old.subset=='all_target']
        joined=seeds.merge(old,on=keys+['gene'],validate='one_to_one')
        assert len(joined)==len(seeds)
        np.testing.assert_allclose(joined.variation_gain_normalized,joined.variation_skill,atol=1e-10)
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),checkpoint_codes=len(saved),rows=len(table),
        max_identity_error=float(table.identity_error.max()),low_support_rows=int(table.low_support.sum()),
        invalid_references=int((table.reference_mse<=0).sum()),input_hashes=input_hashes,
        script_sha256=digest(__file__),spec_sha256=digest(HERE/'DECOMPOSITION_ADDENDUM.md')))
    print(json.dumps({'status':'complete','codes':len(saved),'max_identity_error':float(table.identity_error.max())}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--source',choices=['fixed','temporal'],default='fixed');a=p.parse_args()
    with threadpool_limits(limits=1):run(guard(a.root),a.source)
