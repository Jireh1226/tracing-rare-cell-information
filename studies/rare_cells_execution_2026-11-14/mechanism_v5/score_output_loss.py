"""Held-out scoring after the complete, prespecified four-corner grid."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from readout_geometry import factorize,marker_excluded,basis,affine_fit,outcome,donor_weights,components
from common import guard,digest,save,now


def score(y,p,mean):
    result=outcome(y,p,mean)
    zero=np.asarray(y)==0
    result['zero_mse']=float(np.square(np.asarray(p)[zero]).mean()) if zero.any() else np.nan
    return result


def run(root):
    source=HERE/'output_loss'; receipt=json.loads((source/'SUMMARY.json').read_text())
    assert receipt['status']=='complete' and len(receipt['runs'])==60
    assert {(r['fold'],r['seed'],r['m'],r['c']) for r in receipt['runs']}=={
        (f,s,m,c) for f in range(3) for s in range(5) for m in [0,1] for c in [0,1]}
    assert all(digest(root/p)==h for p,h in receipt['input_hashes'].items())
    for r in receipt['runs']:
        done=json.loads((root/r['run']/'RESULT.json').read_text())
        assert done['status']=='complete' and done['optimizer_steps']==16000
        assert digest(root/r['run']/'checkpoint_0400.npz')==done['checkpoint_sha256']
    out=HERE/'output_scores';out.mkdir(exist_ok=True)
    assert not (out/'START.json').exists(),'Preserve existing scoring attempt'
    (out/'parts').mkdir(exist_ok=True)
    paths=[source/'SUMMARY.json',HERE/'OUTPUT_LOSS_SPEC.md',HERE/'READOUT_GEOMETRY_SPEC.md',Path(__file__),
           Path(factorize.__code__.co_filename),Path(basis.__code__.co_filename),
           Path(affine_fit.__code__.co_filename),Path(outcome.__code__.co_filename),
           Path(donor_weights.__code__.co_filename),Path(guard.__code__.co_filename),Path(components.__code__.co_filename),
           root/'data/raw/hca_observations.csv.gz']
    paths += [root/r['run']/'checkpoint_0400.npz' for r in receipt['runs']]
    paths += [root/r['run']/'RESULT.json' for r in receipt['runs']]
    for f in range(3):
        d=root/f'data/processed/fold_{f}'
        paths += [d/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
        paths += [d/f'samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    records=[];geoms=[];decoder=[];complement=[];population_support=[]
    for f in range(3):
        d=root/f'data/processed/fold_{f}';x=sparse.load_npz(d/'expression_log1p.npz').astype(float)
        part=np.load(d/'partitions.npz');test=part['test'];target_test=test[labels[test]=='cDC2']
        reserved=part['probe'][labels[part['probe']]=='cDC2'];assert len(reserved)==100
        meta=json.loads((d/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        notmarker=np.setdiff1d(np.arange(x.shape[1]),markers)
        genes=pd.read_csv(d/'genes.csv',index_col=0);yt=x[target_test][:,markers].toarray()
        xt=x[test].toarray()
        for donor in meta['test_donors']:
            for pop in ['cDC2','Pre-cDC','other']:
                mask=(labels[test]==pop) if pop!='other' else ~np.isin(labels[test],['cDC2','Pre-cDC'])
                population_support.append(dict(fold=f,donor=donor,population=pop,n=int(((donors[test]==donor)&mask).sum())))
        for r in [a for a in receipt['runs'] if a['fold']==f]:
            seed=r['seed'];lo=np.load(d/f'samples_seed_{seed}.npz')['low'];seen=lo[labels[lo]=='cDC2']
            assert len(seen)==100 and not np.isin(reserved,np.r_[lo,test]).any()
            assert not set(donors[np.r_[seen,reserved]])&set(donors[test])
            mean=donor_weights(donors[seen])@x[seen][:,markers].toarray()
            global_mean=np.asarray(x[lo].mean(0)).ravel()
            cp=np.load(root/r['run']/'checkpoint_0400.npz');W=cp['W'].astype(float);b=cp['b'].astype(float)
            Q=basis(W);geom=factorize(W)
            ident=dict(fold=f,seed=seed,m=r['m'],c=r['c']);name=f"f{f}_s{seed}_m{r['m']}_c{r['c']}"
            coefs={};checks=[];start=len(records)
            for j,k in enumerate(markers):
                geoms.append(ident|dict(gene=str(genes.gene_symbols.iloc[k]),local_gene=int(k),
                    **{n:float(geom[n][k]) for n in ['D','leverage','spectral_factor']}))
            zt=np.asarray(x[target_test]@Q.T)
            for readout_set,rows in [('seen',seen),('reserved',reserved)]:
                z=np.asarray(x[rows]@Q.T);y=x[rows][:,markers].toarray();w=donor_weights(donors[rows])
                for j,k in enumerate(markers):
                    for mode in ['full','context']:
                        zz=z if mode=='full' else marker_excluded(z,y[:,j],Q[:,k])
                        tt=zt if mode=='full' else marker_excluded(zt,yt[:,j],Q[:,k])
                        coef,intercept,info=affine_fit(zz,y[:,j:j+1],w)
                        pred=(tt@coef+intercept).ravel();key=f'{readout_set}_{mode}_{j}'
                        coefs[key+'_coef']=coef;coefs[key+'_intercept']=intercept
                        checks.append(dict(readout_set=readout_set,mode=mode,gene=str(genes.gene_symbols.iloc[k]),**info))
                        for donor in meta['test_donors']:
                            use=donors[target_test]==donor
                            records.append(ident|dict(readout_set=readout_set,mode=mode,donor=donor,
                                gene=str(genes.gene_symbols.iloc[k]))|score(yt[use,j],pred[use],mean[j]))
            predicted=np.maximum((xt@W.T)@W+b,0.)
            for donor in meta['test_donors']:
                for pop in ['cDC2','Pre-cDC','other']:
                    popmask=(labels[test]==pop) if pop!='other' else ~np.isin(labels[test],['cDC2','Pre-cDC'])
                    use=(donors[test]==donor)&popmask
                    if not use.any():continue
                    for j,k in enumerate(markers):
                        # Common target reference enables decoder/readout comparison;
                        # non-target reference is the same low-pool training mean.
                        ref=mean[j] if pop=='cDC2' else global_mean[k]
                        decoder.append(ident|dict(donor=donor,population=pop,gene=str(genes.gene_symbols.iloc[k]))|
                            score(xt[use,k],predicted[use,k],ref))
                    err=np.square(predicted[use][:,notmarker]-xt[use][:,notmarker]).mean()
                    ref=np.square(xt[use][:,notmarker]-global_mean[notmarker]).mean()
                    complement.append(ident|dict(donor=donor,population=pop,n=int(use.sum()),
                        mse=float(err),reference_mse=float(ref)))
            np.savez_compressed(out/'parts'/f'{name}_coefficients.npz',basis=Q,seen_rows=seen,
                reserved_rows=reserved,**coefs)
            pd.DataFrame(records[start:]).to_csv(out/'parts'/f'{name}.csv',index=False)
            save(out/'parts'/f'{name}_audit.json',dict(identity=ident,fits=checks,reference_mean=mean,
                checkpoint_sha256=digest(root/r['run']/'checkpoint_0400.npz')))
            print(json.dumps(ident|dict(status='complete')),flush=True)
    for name,rows in [('scores',records),('marker_geometry',geoms),('decoder',decoder),('complement',complement)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    pd.DataFrame(population_support).to_csv(out/'population_support.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),encoders=60,score_rows=len(records),
        geometry_rows=len(geoms),decoder_rows=len(decoder),complement_rows=len(complement),input_hashes=hashes,
        output_hashes={name:digest(out/name) for name in ['scores.csv','marker_geometry.csv','decoder.csv','complement.csv','population_support.csv']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
