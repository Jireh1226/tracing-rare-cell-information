"""Training-only scalar context checks and exact low/weighted source swaps."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
sys.path.insert(0,str(HERE.parent/'amendment_v3'))
from common import digest,guard,save,now
from decoder_controls import affine_fit
from expression_components import components
from gate_audit import checkpoint_list,donor_weights


def technical_features(qc,cycle,train):
    numeric=np.column_stack([np.log1p(qc.library_size),np.log1p(qc.detected_genes),
                             qc.mitochondrial_fraction])
    mu=numeric[train].mean(0);sd=numeric[train].std(0)
    sd=np.where(sd>0,sd,1.)
    levels=sorted(set(cycle[train]))
    x=np.column_stack([(numeric-mu)/sd]+[(cycle==c).astype(float) for c in levels[1:]])
    assert np.isfinite(x).all()
    return x,dict(mean=mu,scale=sd,cycle_levels=levels)


def permutation_blocks(qc,cycle,train,test,donors):
    cuts=np.median(np.column_stack([qc.library_size,qc.detected_genes])[train],axis=0)
    lib=np.asarray(qc.library_size)[test]>cuts[0]
    det=np.asarray(qc.detected_genes)[test]>cuts[1]
    tags=list(zip(donors[test],lib.tolist(),det.tolist(),cycle[test]))
    ids={};blocks=[]
    for row,tag in enumerate(tags):
        if tag not in ids:ids[tag]=len(blocks);blocks.append([])
        blocks[ids[tag]].append(row)
    return [np.array(g,dtype=int) for g in blocks],cuts


def permute_within(blocks,n,seed):
    rng=np.random.default_rng(seed);p=np.arange(n)
    for g in blocks:p[g]=rng.permutation(g)
    return p


def outcome(y,p,mean):
    v=components(y,p);positive=y>0
    return dict(n=len(y),n_positive=int(positive.sum()),n_zero=int((~positive).sum()),
        mse=float(np.square(y-p).mean()),reference_mse=float(np.square(y-mean).mean()),
        bias_squared=float((p.mean()-y.mean())**2),
        positive_mse=float(np.square(y[positive]-p[positive]).mean()) if positive.any() else np.nan,
        **{k:v[k] for k in ['variation_gain','amplitude','zero_penalty','separation']})


def shapley(values):
    """values[mask] is loss improvement from that subset of 3 changes."""
    values=np.asarray(values,dtype=float);assert values.shape[0]==8
    result=[];marginals=[]
    for j in range(3):
        total=np.zeros(values.shape[1:]);edges=[]
        for mask in range(8):
            if mask&(1<<j):continue
            k=mask.bit_count();weight=math.factorial(k)*math.factorial(2-k)/math.factorial(3)
            difference=values[mask|(1<<j)]-values[mask]
            total+=weight*difference;edges.append(difference)
        result.append(total);marginals.append(np.array(edges))
    result=np.array(result)
    np.testing.assert_allclose(result.sum(0),values[7]-values[0],atol=1e-9,rtol=1e-9)
    return result,np.array(marginals)


def inputs(root,stage):
    out=root/'mechanism_v4'/stage;out.mkdir(exist_ok=True)
    if (out/'START.json').exists():raise RuntimeError('Preserve existing started follow-up')
    (out/'parts').mkdir(exist_ok=True);fits=checkpoint_list(root)
    paths=[HERE/'FOLLOWUP_SPEC.md',Path(__file__),HERE/'gate_audit.py',
           Path(affine_fit.__code__.co_filename),Path(components.__code__.co_filename),
           Path(donor_weights.__code__.co_filename),Path(guard.__code__.co_filename),
           root/'data/raw/hca_observations.csv.gz',root/'data/raw/hca_qc.csv.gz']
    paths += [root/n for n in ['results/main_fits_v1/SUMMARY.json','amendment_v2/zero/SUMMARY.json',
              'amendment_v3/temporal/SUMMARY.json']]
    for f in range(3):
        folder=root/f'data/processed/fold_{f}'
        paths += [folder/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
        paths += [folder/f'samples_seed_{s}.npz' for s in range(5)]
    paths += [root/a['checkpoint'] for a in fits]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    qc=pd.read_csv(root/'data/raw/hca_qc.csv.gz',index_col=0)
    assert obs.index.equals(qc.index)
    return out,fits,hashes,obs,qc


def context(root):
    out,fits,hashes,obs,qc=inputs(root,'context')
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    cycle=obs.CyclePhase.fillna('missing').astype(str).to_numpy() if 'CyclePhase' in obs else np.full(len(obs),'missing')
    records=[];nulls=[];audits=[]
    for fold in range(3):
        folder=root/f'data/processed/fold_{fold}'
        x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        parts=np.load(folder/'partitions.npz');test=parts['test'][labels[parts['test']]=='cDC2']
        meta=json.loads((folder/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        genes=pd.read_csv(folder/'genes.csv',index_col=0);yt=x[test][:,markers].toarray()
        for a in [a for a in fits if a['fold']==fold]:
            start=len(records);startnull=len(nulls)
            seed=a['seed'];sample=np.load(folder/f'samples_seed_{seed}.npz')['low']
            train=sample[labels[sample]=='cDC2'];assert len(train)==100
            assert not np.isin(train,np.r_[parts['test'],parts['validation'],parts['probe']]).any()
            assert not set(donors[train])&set(donors[test])
            w=donor_weights(donors[train]);yr=x[train][:,markers].toarray();mean=w@yr
            cp=np.load(root/a['checkpoint']);W=cp['W'].astype(float)
            coeff=W.T@W[:,markers];coeff[markers,np.arange(len(markers))]=0.
            cr=np.asarray(x[train]@coeff);ct=np.asarray(x[test]@coeff)
            tech,details=technical_features(qc,cycle,train)
            details['unseen_test_cycle_counts']={str(d):int((~np.isin(cycle[test][donors[test]==d],details['cycle_levels'])).sum())
                                                 for d in meta['test_donors']}
            blocks,cuts=permutation_blocks(qc,cycle,train,test,donors)
            mobile=np.zeros(len(test),dtype=bool)
            for block in blocks:
                if len(block)>1:mobile[block]=True
            pred={name:np.zeros_like(yt) for name in ['context','technical','technical_context']}
            beta_save={};intercepts={};ranks={}
            for name in pred:
                beta_save[name]=[];intercepts[name]=[];ranks[name]=[]
                for j in range(len(markers)):
                    zr=cr[:,j:j+1] if name=='context' else tech[train]
                    zt=ct[:,j:j+1] if name=='context' else tech[test]
                    if name=='technical_context':zr=np.column_stack([zr,cr[:,j]]);zt=np.column_stack([zt,ct[:,j]])
                    beta,intercept,diag=affine_fit(zr,yr[:,j:j+1],w)
                    pred[name][:,j]=(zt@beta+intercept).ravel()
                    beta_save[name].append(beta.ravel());intercepts[name].append(float(intercept[0]));ranks[name].append(diag['rank'])
            pred['mean']=np.broadcast_to(mean,yt.shape)
            ident={k:a[k] for k in ['fold','seed','model','condition','epoch']}
            for donor in meta['test_donors']:
                mask=donors[test]==donor;assert mask.any()
                for j,k in enumerate(markers):
                    for decoder,p in pred.items():
                        records.append(ident|dict(donor=donor,gene=str(genes.gene_symbols.iloc[k]),decoder=decoder)|
                                       outcome(yt[mask,j],p[mask,j],mean[j]))
            if a['model']=='relu' and a['epoch']==1600 and a['condition'] in ['low','weighted']:
                slopes=np.array(beta_save['technical_context'])[:,-1]
                for repeat in range(20):
                    perm=permute_within(blocks,len(test),2900000+fold*1000+seed*20+repeat)
                    pn=pred['technical_context']+(ct[perm]-ct)*slopes
                    for donor in meta['test_donors']:
                        mask=donors[test]==donor
                        for j,k in enumerate(markers):
                            nulls.append(ident|dict(repeat=repeat,donor=donor,gene=str(genes.gene_symbols.iloc[k]),
                                moved_fraction=float((perm[mask]!=np.flatnonzero(mask)).mean()),
                                mobile_fraction=float(mobile[mask].mean()))|outcome(yt[mask,j],pn[mask,j],mean[j]))
            name=f"f{fold}_s{seed}_{a['model']}_{a['condition']}_e{a['epoch']}"
            pd.DataFrame(records[start:]).to_csv(out/'parts'/f'{name}.csv',index=False)
            if len(nulls)>startnull:pd.DataFrame(nulls[startnull:]).to_csv(out/'parts'/f'{name}_null.csv',index=False)
            save(out/'parts'/f'{name}_coefficients.json',dict(identity=ident,training_rows=train,
                test_rows_sha256=__import__('hashlib').sha256(test.tobytes()).hexdigest(),
                beta=beta_save,intercepts=intercepts,ranks=ranks,technical_transform=details,
                permutation_cutpoints=cuts,training_weights=w))
            audits.append(ident);print(json.dumps(ident|dict(status='context checked')),flush=True)
    pd.DataFrame(records).to_csv(out/'scores.csv',index=False)
    pd.DataFrame(nulls).to_csv(out/'null_scores.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),checkpoints=len(audits),
        rows=len(records),null_rows=len(nulls),input_hashes=hashes))


def swaps(root):
    out,fits,hashes,obs,qc=inputs(root,'swaps')
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    groups=np.where(labels=='cDC2','cDC2',np.where(labels=='Pre-cDC','Pre-cDC','other'))
    lookup={(a['fold'],a['seed'],a['epoch'],a['condition']):a for a in fits if a['model']=='relu'}
    records=[]
    for fold in range(3):
        folder=root/f'data/processed/fold_{fold}'
        x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        parts=np.load(folder/'partitions.npz');test=parts['test'];xt=x[test]
        meta=json.loads((folder/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        genes=pd.read_csv(folder/'genes.csv',index_col=0);y=xt[:,markers].toarray()
        for seed,epoch in itertools.product(range(5),[400,1600]):
            start=len(records);terms=[]
            for condition in ['low','weighted']:
                a=lookup[fold,seed,epoch,condition];cp=np.load(root/a['checkpoint'])
                W,b=cp['W'].astype(float),cp['b'][markers].astype(float)
                direct=y*np.square(W[:,markers]).sum(0)
                ctx=np.asarray(xt@W.T)@W[:,markers]-direct
                terms.append((direct,ctx,b))
            errors=[]
            for mask in range(8):
                pre=sum(terms[(mask>>j)&1][j] for j in range(3))
                errors.append(np.square(np.maximum(pre,0)-y))
            benefits=np.array([errors[0]-e for e in errors]);attribution,marginal=shapley(benefits)
            for donor in meta['test_donors']:
                for population in ['cDC2','Pre-cDC','other']:
                    pm=(donors[test]==donor)&(groups[test]==population)
                    for j,k in enumerate(markers):
                        for subset in ['all','positive','zero']:
                            use=pm.copy()
                            if subset=='positive':use &= y[:,j]>0
                            if subset=='zero':use &= y[:,j]==0
                            ident=dict(fold=fold,seed=seed,epoch=epoch,donor=donor,population=population,
                                       subset=subset,gene=str(genes.gene_symbols.iloc[k]),n=int(use.sum()))
                            if not use.any():records.append(ident);continue
                            row=ident|dict(low_mse=float(errors[0][use,j].mean()),weighted_mse=float(errors[7][use,j].mean()),
                                           total_gain=float(benefits[7,use,j].mean()))
                            for bit,name in enumerate(['direct','context','bias']):
                                row[name+'_shapley']=float(attribution[bit,use,j].mean())
                                for edge in range(4):row[f'{name}_edge_{edge}']=float(marginal[bit,edge,use,j].mean())
                            for mask in range(8):row[f'hybrid_{mask}_gain']=float(benefits[mask,use,j].mean())
                            np.testing.assert_allclose(sum(row[n+'_shapley'] for n in ['direct','context','bias']),row['total_gain'],atol=1e-9)
                            records.append(row)
            pd.DataFrame(records[start:]).to_csv(out/'parts'/f'f{fold}_s{seed}_e{epoch}.csv',index=False)
            print(json.dumps(dict(fold=fold,seed=seed,epoch=epoch,status='swapped')),flush=True)
    pd.DataFrame(records).to_csv(out/'scores.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),paired_networks=30,rows=len(records),input_hashes=hashes))
    save(out/'EDGE_MANIFEST.json',dict(bit_names=['direct','context','bias'],
        direct=[0,2,4,6],context=[0,1,4,5],bias=[0,1,2,3],
        interpretation='Each numbered edge adds its component to the indicated subset mask; 0=low, 1=weighted.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('stage',choices=['context','swaps']);a=p.parse_args();root=guard(a.root)
    with threadpool_limits(limits=2):{'context':context,'swaps':swaps}[a.stage](root)
