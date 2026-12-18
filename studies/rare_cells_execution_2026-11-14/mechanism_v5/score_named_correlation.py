"""Crossed learning/evaluation distributions with common500-cell readouts."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from named_correlation import assignments,NAMES
from channel_core import fit_within,metric,original_prediction
from readout_geometry import basis,factorize
from summarize_readouts import panels,interval
from common import guard,save,digest,now
METRICS=['mse','bias_squared','variation_skill','centered_r2']


def evaluation_draws(groups,fold,seed,role):
    return np.array([[assignments(groups,np.ones(len(groups),bool),np.random.default_rng(
        np.random.SeedSequence([947219,fold,seed,role,j,rep]))) for j in range(2)] for rep in range(10)])


def altered(z,y,Q,positions,indices,draws):
    yy=y.copy();zz=z.copy()
    for j,(pos,k) in enumerate(zip(positions,indices)):
        value=y[draws[j],pos];zz+=(value-y[:,pos])[:,None]*Q[:,k];yy[:,pos]=value
    return zz,yy


def effects(seed,groups,metrics):
    records=[]
    for key,g in seed.groupby(groups):
        if not isinstance(key,tuple):key=(key,)
        ident=dict(zip(groups,key))
        for m in metrics:
            p=g.pivot(index='seed',columns=['training','priority'],values=m).reindex(range(5))
            a,b,c,d=[p[k] for k in [('factual',0),('factual',1),('shuffled',0),('shuffled',1)]]
            for name,v in [('priority_factual',b-a),('priority_shuffled',d-c),
                           ('interaction',d-c-b+a),('shuffle_uniform',c-a),('shuffle_priority',d-b)]:
                records.append(ident|dict(metric=m,contrast=name)|interval(v))
    return pd.DataFrame(records)


def run(root):
    src=HERE/'named_correlation/SUMMARY.json';receipt=json.loads(src.read_text());assert receipt['status']=='complete' and len(receipt['runs'])==30
    assert {(r['fold'],r['seed'],r['m']) for r in receipt['runs']}=={(f,s,m) for f in range(3) for s in range(5) for m in [0,1]}
    assert all(digest(root/p)==h for p,h in receipt['input_hashes'].items())
    launch=json.loads((HERE/'NAMED_LAUNCH.json').read_text());assert all(digest(root/p)==h for p,h in launch['input_hashes'].items())
    out=HERE/'named_scores';out.mkdir(exist_ok=False);(out/'parts').mkdir();(out/'assignments').mkdir()
    models=[]
    for r in receipt['runs']:
        models.append(dict(fold=r['fold'],seed=r['seed'],priority=r['m'],training='shuffled',run=r['run']))
        models.append(dict(fold=r['fold'],seed=r['seed'],priority=r['m'],training='factual',
            run=f"mechanism_v5/output_loss/f{r['fold']}_s{r['seed']}_m{r['m']}_c0"))
    assert len({(r['fold'],r['seed'],r['priority'],r['training']) for r in models})==60
    paths=[src,Path(__file__),HERE/'NAMED_CORRELATION_V2_SPEC.md',HERE/'NAMED_LAUNCH.json']
    paths += [Path(f.__code__.co_filename) for f in [fit_within,metric,original_prediction,basis,factorize,panels,interval]]
    paths += [root/p for p in launch['input_hashes']]
    paths += [root/r['run']/'checkpoint_0400.npz' for r in models]
    hashes={str(p.relative_to(root)):digest(p) for p in paths};save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy();raws=[];geo=[];numerics=[];start=time.monotonic()
    for f in range(3):
        data=root/f'data/processed/fold_{f}';x=sparse.load_npz(data/'expression_log1p.npz').astype(float)
        part=np.load(data/'partitions.npz');meta=json.loads((data/'manifest.json').read_text())
        markers=np.array(meta['panel_local']['cDC2']);genes=pd.read_csv(data/'genes.csv',index_col=0).gene_symbols.to_numpy()
        indices=np.array([np.flatnonzero(genes==n).item() for n in NAMES]);positions=np.array([np.flatnonzero(markers==k).item() for k in indices])
        rr=np.load(HERE/f'readout_pool/fold_{f}.npz')['n500'];tt=part['test'][labels[part['test']]=='cDC2']
        assert len(rr)==500 and not np.isin(rr,np.r_[part['validation'],part['test']]).any()
        yr=x[rr][:,markers].toarray();yt=x[tt][:,markers].toarray();draws={}
        for s in range(5):
            low=np.load(data/f'samples_seed_{s}.npz')['low'];assert not np.isin(rr,low).any()
            dr=evaluation_draws(donors[rr],f,s,0);dt=evaluation_draws(donors[tt],f,s,1)
            draws[s]=(dr,dt);np.savez_compressed(out/'assignments'/f'f{f}_s{s}.npz',readout_rows=rr,test_rows=tt,readout=dr,test=dt,indices=indices)
        for r in [r for r in models if r['fold']==f]:
            cp=root/r['run']/'checkpoint_0400.npz';done=json.loads((root/r['run']/'RESULT.json').read_text())
            assert done['status']=='complete' and done['optimizer_steps']==16000 and digest(cp)==done['checkpoint_sha256']
            a=np.load(cp);W=a['W'].astype(float);b=a['b'].astype(float);Q=basis(W);g=factorize(W)
            ident={k:r[k] for k in ['fold','seed','priority','training']};zr=np.asarray(x[rr]@Q.T);zt=np.asarray(x[tt]@Q.T)
            for j,k in enumerate(markers):geo.append(ident|dict(gene=genes[k],**{v:float(g[v][k]) for v in ['D','leverage','spectral_factor']}))
            coefficients={};rows=[]
            for rep in [-1]+list(range(10)):
                distribution='factual' if rep==-1 else 'permuted'
                if rep==-1:tr,te,ar,at=zr,zt,yr,yt
                else:
                    dr,dt=draws[r['seed']];tr,ar=altered(zr,yr,Q,positions,indices,dr[rep]);te,at=altered(zt,yt,Q,positions,indices,dt[rep])
                original=original_prediction(te,Q,W,b,markers)
                for j,k in enumerate(markers):
                    predictions={'original':original[:,j]}
                    for mode in ['full','context']:
                        train=tr if mode=='full' else tr-ar[:,j,None]*Q[:,k]
                        test=te if mode=='full' else te-at[:,j,None]*Q[:,k]
                        beta,intercept,info=fit_within(train,ar[:,j],donors[rr]);predictions[mode]=(test@beta+intercept).ravel()
                        numerics.append(ident|dict(rep=rep,gene=genes[k],mode=mode,rank=info['rank'],
                            smallest_singular=float(info['singular_values'][-1]),slope_norm=float(np.linalg.norm(beta))))
                        key=f'r{rep}_j{j}_{mode}';coefficients[key+'_beta']=beta;coefficients[key+'_intercept']=intercept
                    for mode,pred in predictions.items():
                        for donor in meta['test_donors']:
                            use=donors[tt]==donor;measured=metric(at[use,j],pred[use],yt[use,j])
                            np.testing.assert_allclose(measured['variance_sum'],measured['reference_variance_sum'],atol=1e-12)
                            if measured['variance_sum']>0:np.testing.assert_allclose(measured['variation_skill'],measured['centered_r2'],atol=1e-10)
                            rows.append(ident|dict(gene=genes[k],donor=donor,mode=mode,distribution=distribution,rep=rep)|measured)
            name=f"f{f}_s{r['seed']}_{r['training']}_p{r['priority']}"
            frame=pd.DataFrame(rows);frame.to_csv(out/'parts'/f'{name}.csv.gz',index=False,compression='gzip')
            np.savez_compressed(out/'parts'/f'{name}.npz',Q=Q,**coefficients);raws.append(frame)
            save(out/'PROGRESS.json',dict(utc=now(),completed=len(raws),total=60,seconds=time.monotonic()-start))
    raw=pd.concat(raws,ignore_index=True)
    rawkeys=['fold','seed','training','priority','distribution','mode','gene','donor','rep']
    assert len(raw)==105600 and not raw.duplicated(rawkeys).any()
    counts=raw.groupby(rawkeys[:-1]).rep.nunique()
    assert (counts.xs('factual',level='distribution')==1).all()
    assert (counts.xs('permuted',level='distribution')==10).all()
    coverage=[set(map(tuple,g[['fold','mode','gene','donor','distribution','rep']].to_numpy())) for _,g in raw.groupby(['seed','training','priority'])]
    assert len(coverage)==20 and all(g==coverage[0] for g in coverage)
    raw.to_csv(out/'raw_scores.csv.gz',index=False,compression='gzip')
    pd.DataFrame(numerics).to_csv(out/'numerics.csv',index=False)
    keys=['seed','training','priority','distribution','mode','gene','donor']
    means=raw.groupby(keys,as_index=False)[METRICS].mean();means.to_csv(out/'scores.csv',index=False)
    seed=panels(means,['seed','training','priority','distribution','mode'],METRICS,'donor');seed.to_csv(out/'seed_metrics.csv',index=False)
    effects(seed,['distribution','mode','gene'],METRICS).to_csv(out/'contrasts.csv',index=False)
    levels=[]
    for key,v in seed.groupby(['training','priority','distribution','mode','gene']):
        for m in METRICS:levels.append(dict(zip(['training','priority','distribution','mode','gene'],key))|dict(metric=m)|interval(v.sort_values('seed')[m]))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False)
    geometry=pd.DataFrame(geo);geometry.to_csv(out/'geometry.csv',index=False)
    gs=panels(geometry,['seed','training','priority'],['D','leverage','spectral_factor'],'fold');gs.to_csv(out/'geometry_seed_metrics.csv',index=False)
    effects(gs,['gene'],['D','leverage','spectral_factor']).to_csv(out/'geometry_contrasts.csv',index=False)
    # Aggregate repetitions only AFTER collecting all donor folds.
    reps=panels(raw[raw.rep>=0],['seed','training','priority','distribution','mode','rep'],METRICS,'donor')
    reps.to_csv(out/'repetition_seed_metrics.csv',index=False)
    repkeys=['seed','training','priority','distribution','mode','gene']
    assert not reps.duplicated(repkeys+['rep']).any()
    avg=reps.groupby(repkeys,as_index=False)[METRICS].mean()
    check=avg.merge(seed[seed.distribution=='permuted'],on=repkeys,suffixes=('_rep','_primary'),validate='one_to_one')
    assert len(check)==len(avg)==len(seed[seed.distribution=='permuted'])
    for m in METRICS:np.testing.assert_allclose(check[m+'_rep'],check[m+'_primary'],atol=1e-10,equal_nan=True)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),input_hashes=hashes,models=60,
        output_hashes={n:digest(out/n) for n in ['scores.csv','raw_scores.csv.gz','seed_metrics.csv','contrasts.csv','levels.csv',
            'geometry.csv','geometry_seed_metrics.csv','geometry_contrasts.csv','repetition_seed_metrics.csv','numerics.csv']},
        part_hashes={str(p.relative_to(out)):digest(p) for sub in ['parts','assignments'] for p in (out/sub).iterdir()}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
