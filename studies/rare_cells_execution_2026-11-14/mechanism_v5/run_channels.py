"""Controlled input-innovation and contextual-source assay; no AE training."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from channel_core import sources,fit_within,reassign,metric,original_prediction
from readout_geometry import entries,basis,donor_weights
from common import guard,digest,save,now


def model_entries(root):
    old=[a for a in entries(root) if (a['encoder']=='relu' and a['epoch']==1600 or a['encoder']=='pca')
         and a['condition'] in ['low','weighted']]
    receipt=json.loads((HERE/'output_loss/SUMMARY.json').read_text())
    assert receipt['status']=='complete' and len(receipt['runs'])==60
    new=[dict(fold=a['fold'],seed=a['seed'],encoder='factorial',epoch=400,
              condition=f"m{a['m']}_c{a['c']}",checkpoint=a['run']+'/checkpoint_0400.npz') for a in receipt['runs']]
    result=old+new;assert len(result)==120
    return result


def draws(values,groups,fold,seed,j,role):
    indices=[]
    for rep in range(10):
        rng=np.random.default_rng(np.random.SeedSequence([89231,fold,seed,j,role,rep]))
        _,ix=reassign(values,groups,rng);indices.append(ix)
    return np.array(indices,dtype=np.int32)


def run(root):
    out=HERE/'channels';out.mkdir(exist_ok=True)
    assert not (out/'START.json').exists(),'Preserve existing attempt'
    (out/'parts').mkdir(exist_ok=True);(out/'assignments').mkdir(exist_ok=True)
    models=model_entries(root)
    paths=[HERE/'CHANNEL_SPEC.md',Path(__file__),Path(sources.__code__.co_filename),
        Path(basis.__code__.co_filename),Path(entries.__code__.co_filename),Path(donor_weights.__code__.co_filename),
        Path(guard.__code__.co_filename),HERE/'output_loss/SUMMARY.json',root/'data/raw/hca_observations.csv.gz']
    paths += [root/a['checkpoint'] for a in models]
    for f in range(3):
        d=root/f'data/processed/fold_{f}'
        paths += [d/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),models=models,input_hashes=hashes,repetitions=10))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels=obs.AuthorCellType.to_numpy();donors=obs.donor_id.to_numpy()
    aggregated=[];support=[];numerics=[];started=time.monotonic()
    for f in range(3):
        d=root/f'data/processed/fold_{f}';x=sparse.load_npz(d/'expression_log1p.npz').astype(float)
        part=np.load(d/'partitions.npz');rr=part['probe'][labels[part['probe']]=='cDC2'];tt=part['test'][labels[part['test']]=='cDC2']
        assert len(rr)==100 and not np.isin(rr,np.r_[part['train'],part['validation'],part['test']]).any()
        assert not set(donors[rr])&set(donors[tt])
        meta=json.loads((d/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        genes=pd.read_csv(d/'genes.csv',index_col=0)
        yr=x[rr][:,markers].toarray();yt=x[tt][:,markers].toarray();weights=donor_weights(donors[rr])
        assignments={}
        for seed in range(5):
            records={}
            for j in range(len(markers)):
                for role,values,groups in [(0,yr[:,j],donors[rr]),(1,yt[:,j],donors[tt])]:
                    records[f'j{j}_role{role}']=draws(values,groups,f,seed,j,role)
            assignments[seed]=records
            np.savez_compressed(out/'assignments'/f'f{f}_s{seed}.npz',train_rows=rr,test_rows=tt,**records)
        for a in [m for m in models if m['fold']==f]:
            cp=np.load(root/a['checkpoint']);W=cp['W'].astype(float);Q=basis(W)
            b=cp['b'].astype(float) if a['encoder']!='pca' else None
            zr=np.asarray(x[rr]@Q.T);zt=np.asarray(x[tt]@Q.T)
            ident={k:a[k] for k in ['fold','seed','encoder','condition','epoch']}
            name=f"f{f}_s{a['seed']}_{a['encoder']}_{a['condition']}_e{a['epoch']}"
            rows=[];saved={};audit=[]
            for j,k in enumerate(markers):
                complement=np.array([i for i in range(len(markers)) if i!=j])
                q=Q[:,k];cr=zr-yr[:,j,None]*q;mu_c=weights@cr
                for rep in [-1]+list(range(10)):
                    distribution='factual' if rep==-1 else 'randomized'
                    ir=np.arange(len(rr)) if rep==-1 else assignments[a['seed']][f'j{j}_role0'][rep]
                    it=np.arange(len(tt)) if rep==-1 else assignments[a['seed']][f'j{j}_role1'][rep]
                    r=yr[ir,j];t=yt[it,j]
                    mu_r=float(weights@r)
                    train,info=sources(zr,yr[:,j],q,mu_c,mu_r,r)
                    test,_=sources(zt,yt[:,j],q,mu_c,mu_r,t)
                    y_train=yr.copy();y_train[:,j]=r;y_test=yt.copy();y_test[:,j]=t
                    beta,intercept,diag=fit_within(train['both'],y_train,donors[rr])
                    saved[f'j{j}_r{rep}_both_beta']=beta;saved[f'j{j}_r{rep}_both_intercept']=intercept
                    audit.append(dict(gene=str(genes.gene_symbols.iloc[k]),rep=rep,norm=info['norm'],
                        rank=diag['rank'],smallest_singular=float(diag['singular_values'][-1]),
                        train_value_changed=float(np.mean(r!=yr[:,j])),test_value_changed=float(np.mean(t!=yt[:,j])),
                        hybrid_outside_factual_range=float(np.mean((test['both']<zt.min(0))|(test['both']>zt.max(0))))))
                    for corner in ['neither','context','direct','both']:
                        predictions={'fixed':test[corner]@beta+intercept}
                        bc,ic,dc=fit_within(train[corner],y_train,donors[rr])
                        audit.append(dict(gene=str(genes.gene_symbols.iloc[k]),rep=rep,corner=corner,
                            refit_rank=dc['rank'],refit_singular_values=dc['singular_values']))
                        predictions['refit']=test[corner]@bc+ic
                        if corner=='both':np.testing.assert_allclose(predictions['fixed'],predictions['refit'],atol=1e-10)
                        if b is not None:predictions['original']=original_prediction(test[corner],Q,W,b,markers)
                        saved[f'j{j}_r{rep}_{corner}_beta']=bc;saved[f'j{j}_r{rep}_{corner}_intercept']=ic
                        for decoder,pred in predictions.items():
                            for donor in meta['test_donors']:
                                use=donors[tt]==donor
                                for task,cols in [('marker',np.array([j])),('complement',complement)]:
                                    result=metric(y_test[use][:,cols],pred[use][:,cols],yt[use][:,cols])
                                    rows.append(ident|dict(gene=str(genes.gene_symbols.iloc[k]),donor=donor,
                                        distribution=distribution,rep=rep,corner=corner,decoder=decoder,task=task)|result)
            raw=pd.DataFrame(rows)
            raw.to_csv(out/'parts'/f'{name}.csv.gz',index=False,compression='gzip')
            keys=['fold','seed','encoder','condition','epoch','gene','donor','distribution','corner','decoder','task']
            metrics=['n','mse','bias_squared','variance_sum','reference_variance_sum','error_variance_sum',
                     'prediction_variance_sum','covariance_sum','variation_gain','variation_skill','centered_r2']
            grouped=raw.groupby(keys,dropna=False)
            avg=grouped[metrics].mean().reset_index()
            counts=grouped[metrics].count().reset_index().rename(columns={m:m+'_valid_reps' for m in metrics})
            avg=avg.merge(counts,on=keys,validate='one_to_one')
            mc=grouped['variation_skill'].agg(['std','count']).reset_index().rename(columns={'std':'mc_sd','count':'mc_count'})
            avg=avg.merge(mc,on=keys,validate='one_to_one');aggregated.append(avg)
            np.savez_compressed(out/'parts'/f'{name}_coefficients.npz',Q=Q,**saved)
            save(out/'parts'/f'{name}_audit.json',audit)
            numerics.extend([ident|item for item in audit]);support.append(ident)
            save(out/'PROGRESS.json',dict(utc=now(),completed=len(support),total=len(models),seconds=time.monotonic()-started))
            print(json.dumps(ident|dict(status='complete',seconds=time.monotonic()-started)),flush=True)
    pd.concat(aggregated,ignore_index=True).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(numerics).to_csv(out/'numerics.csv.gz',index=False,compression='gzip')
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),encoders=len(support),input_hashes=hashes,
        output_hashes={n:digest(out/n) for n in ['scores.csv','numerics.csv.gz']}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
