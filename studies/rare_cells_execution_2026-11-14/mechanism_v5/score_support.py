"""Common reserved-cell factual readouts and geometry for support×mass."""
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
from readout_geometry import factorize,marker_excluded,basis,affine_fit,donor_weights
from score_output_loss import score
from summarize_readouts import panels,interval
from common import guard,save,digest,now


def contrast_table(seed,group,metrics):
    out=[]
    for key,g in seed.groupby(group):
        if not isinstance(key,tuple):key=(key,)
        ident=dict(zip(group,key))
        for metric in metrics:
            p=g.pivot(index='seed',columns=['support','mass'],values=metric).reindex(range(5))
            a,b,c,d=[p[col] for col in [(100,.005),(100,.05),(1000,.005),(1000,.05)]]
            values={'support_at_low_mass':c-a,'support_at_high_mass':d-b,
                'mass_at_low_support':b-a,'mass_at_high_support':d-c,
                'interaction':d-c-b+a,'high_support_low_mass_minus_low_support_high_mass':c-b}
            for name,v in values.items():out.append(ident|dict(metric=metric,contrast=name)|interval(v))
    return pd.DataFrame(out)


def run(root):
    source=HERE/'support_mass';receipt=json.loads((source/'SUMMARY.json').read_text())
    assert receipt['status']=='complete' and len(receipt['runs'])==60
    assert {(r['fold'],r['seed'],r['support'],r['mass']) for r in receipt['runs']}=={
        (f,s,n,m) for f in range(3) for s in range(5) for n in [100,1000] for m in ['005','05']}
    launch=json.loads((HERE/'SUPPORT_LAUNCH.json').read_text())
    assert all(digest(root/p)==h for p,h in launch['input_hashes'].items())
    pool_audit=json.loads((source/'POOL_AUDIT.json').read_text())
    assert all(digest(root/p)==h for p,h in pool_audit['input_hashes'].items())
    for item in pool_audit['runs']:
        assert digest(source/f"f{item['fold']}_s{item['seed']}_rows.npz")==item['rows_sha256']
    out=HERE/'support_scores';out.mkdir(exist_ok=True);assert not (out/'START.json').exists()
    (out/'parts').mkdir(exist_ok=True)
    paths=[source/'SUMMARY.json',HERE/'SUPPORT_MASS_SPEC.md',Path(__file__),
        Path(factorize.__code__.co_filename),Path(basis.__code__.co_filename),Path(affine_fit.__code__.co_filename),
        Path(score.__code__.co_filename),Path(panels.__code__.co_filename),Path(interval.__code__.co_filename)]
    paths += [root/r['run']/'checkpoint_0400.npz' for r in receipt['runs']]
    paths += [root/r['run']/'RESULT.json' for r in receipt['runs']]
    paths += [root/p for p in launch['input_hashes']]
    paths += [HERE/'SUPPORT_LAUNCH.json']
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    rows=[];geometry=[]
    for fold in range(3):
        folder=root/f'data/processed/fold_{fold}';x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        part=np.load(folder/'partitions.npz');meta=json.loads((folder/'manifest.json').read_text())
        rr=part['probe'][labels[part['probe']]=='cDC2'];tt=part['test'][labels[part['test']]=='cDC2']
        markers=np.array(meta['panel_local']['cDC2']);genes=pd.read_csv(folder/'genes.csv',index_col=0)
        yr=x[rr][:,markers].toarray();yt=x[tt][:,markers].toarray();w=donor_weights(donors[rr])
        assert len(rr)==100 and not set(donors[rr])&set(donors[tt])
        for a in [r for r in receipt['runs'] if r['fold']==fold]:
            support=a['support'];mass=.005 if a['mass']=='005' else .05
            ident=dict(fold=fold,seed=a['seed'],support=support,mass=mass)
            samples=np.load(source/f"f{fold}_s{a['seed']}_rows.npz")
            assert not np.isin(rr,samples[f'support{support}']).any()
            low=np.load(folder/f"samples_seed_{a['seed']}.npz")['low']
            ref_rows=low[labels[low]=='cDC2'];mean=donor_weights(donors[ref_rows])@x[ref_rows][:,markers].toarray()
            cp=np.load(root/a['run']/'checkpoint_0400.npz');W=cp['W'].astype(float);b=cp['b'].astype(float)
            done=json.loads((root/a['run']/'RESULT.json').read_text())
            assert done['status']=='complete' and done['optimizer_steps']==16000
            assert digest(root/a['run']/'checkpoint_0400.npz')==done['checkpoint_sha256']
            Q=basis(W);geom=factorize(W);zr=np.asarray(x[rr]@Q.T);zt=np.asarray(x[tt]@Q.T)
            original=np.maximum(np.asarray(x[tt]@W.T)@W[:,markers]+b[markers],0)
            coefficients={};checks=[]
            for j,k in enumerate(markers):
                gene=str(genes.gene_symbols.iloc[k])
                geometry.append(ident|dict(gene=gene,**{n:float(geom[n][k]) for n in ['D','leverage','spectral_factor']}))
                preds={'original':original[:,j]}
                for mode in ['full','context']:
                    train=zr if mode=='full' else marker_excluded(zr,yr[:,j],Q[:,k])
                    test=zt if mode=='full' else marker_excluded(zt,yt[:,j],Q[:,k])
                    beta,intercept,info=affine_fit(train,yr[:,j:j+1],w)
                    preds[mode]=(test@beta+intercept).ravel()
                    coefficients[f'j{j}_{mode}_beta']=beta;coefficients[f'j{j}_{mode}_intercept']=intercept
                    checks.append(dict(gene=gene,mode=mode,**info))
                for mode,pred in preds.items():
                    for donor in meta['test_donors']:
                        use=donors[tt]==donor
                        rows.append(ident|dict(gene=gene,mode=mode,donor=donor)|score(yt[use,j],pred[use],mean[j]))
            name=f"f{fold}_s{a['seed']}_support{support}_mass{a['mass']}"
            np.savez_compressed(out/'parts'/f'{name}.npz',Q=Q,readout_rows=rr,test_rows=tt,**coefficients)
            save(out/'parts'/f'{name}.json',dict(identity=ident,fits=checks,reference_mean=mean))
    raw=pd.DataFrame(rows);raw.to_csv(out/'scores.csv',index=False)
    geo=pd.DataFrame(geometry);geo.to_csv(out/'geometry.csv',index=False)
    keys=['seed','support','mass','mode','donor','gene']
    assert not raw.duplicated(keys).any()
    coverage=[set(map(tuple,g[['mode','donor','gene']].to_numpy())) for _,g in raw.groupby(['seed','support','mass'])]
    assert len(coverage)==20 and all(v==coverage[0] for v in coverage)
    assert (raw.groupby(['seed','mode','donor','gene'])[['n','n_positive','n_zero']].nunique()==1).all().all()
    raw[keys+['n','n_positive','n_zero']].to_csv(out/'support_counts.csv',index=False)
    assert not geo.duplicated(['fold','seed','support','mass','gene']).any()
    raw['skill']=1-raw.mse/raw.reference_mse
    metrics=['mse','skill','bias_squared','positive_mse','zero_mse','variation_gain','amplitude','zero_penalty','separation']
    for m in ['bias_squared','variation_gain','amplitude','zero_penalty','separation']:
        raw[m+'_normalized']=raw[m]/raw.reference_mse;metrics.append(m+'_normalized')
    seeds=panels(raw,['seed','support','mass','mode'],metrics,'donor');seeds.to_csv(out/'seed_metrics.csv',index=False)
    contrast_table(seeds,['mode','gene'],metrics).to_csv(out/'contrasts.csv',index=False)
    gs=panels(geo,['seed','support','mass'],['D','leverage','spectral_factor'],'fold')
    gs.to_csv(out/'geometry_seed_metrics.csv',index=False)
    contrast_table(gs,['gene'],['D','leverage','spectral_factor']).to_csv(out/'geometry_contrasts.csv',index=False)
    levels=[]
    for key,g in seeds.groupby(['support','mass','mode','gene']):
        for m in metrics:levels.append(dict(zip(['support','mass','mode','gene'],key))|dict(metric=m)|interval(g.sort_values('seed')[m]))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    assert all(digest(root/p)==h for p,h in launch['input_hashes'].items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),score_rows=len(raw),geometry_rows=len(geo),
        input_hashes=hashes,output_hashes={n:digest(out/n) for n in ['scores.csv','geometry.csv','support_counts.csv','seed_metrics.csv','contrasts.csv','geometry_contrasts.csv','levels.csv']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
