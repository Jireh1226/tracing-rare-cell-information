"""Partition contextual accessibility into within-panel and external blocks."""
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
from run_channels import model_entries
from readout_geometry import basis,affine_fit,outcome,donor_weights,components
from summarize_readouts import panels,interval
from common import guard,digest,save,now


def blocks(y,Qs,outside,j):
    peers=[i for i in range(y.shape[1]) if i!=j]
    peer=y[:,peers]@Qs[:,peers].T;own=y[:,j,None]*Qs[:,j]
    return dict(full=own+peer+outside,all_context=peer+outside,panel_peers=peer,outside_panel=outside)


def run(root):
    out=HERE/'panel_context';out.mkdir(exist_ok=True);assert not (out/'START.json').exists()
    models=model_entries(root)
    paths=[HERE/'PANEL_CONTEXT_SPEC.md',Path(__file__),Path(model_entries.__code__.co_filename),
           Path(basis.__code__.co_filename),Path(affine_fit.__code__.co_filename),Path(outcome.__code__.co_filename),
           Path(donor_weights.__code__.co_filename),Path(components.__code__.co_filename),
           root/'data/raw/hca_observations.csv.gz',HERE/'readouts/scores.csv',HERE/'output_scores/scores.csv',
           HERE/'readouts/SUMMARY.json',HERE/'output_scores/SUMMARY.json',HERE/'output_loss/SUMMARY.json',
           Path(panels.__code__.co_filename),Path(interval.__code__.co_filename),Path(guard.__code__.co_filename)]
    paths += [root/m['checkpoint'] for m in models]
    for f in range(3):
        d=root/f'data/processed/fold_{f}'
        paths += [d/n for n in ['expression_log1p.npz','partitions.npz','genes.csv','manifest.json']]
        paths += [d/f'samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths};save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy();rows=[]
    (out/'coefficients').mkdir(exist_ok=True)
    for f in range(3):
        d=root/f'data/processed/fold_{f}';x=sparse.load_npz(d/'expression_log1p.npz').astype(float)
        part=np.load(d/'partitions.npz');tt=part['test'][labels[part['test']]=='cDC2'];rr=part['probe'][labels[part['probe']]=='cDC2']
        assert len(rr)==100;meta=json.loads((d/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        nonpanel=np.setdiff1d(np.arange(x.shape[1]),markers)
        genes=pd.read_csv(d/'genes.csv',index_col=0);yt=x[tt][:,markers].toarray()
        for a in [m for m in models if m['fold']==f]:
            lo=np.load(d/f"samples_seed_{a['seed']}.npz")['low'];seen=lo[labels[lo]=='cDC2']
            assert len(seen)==100 and not np.isin(rr,np.r_[lo,part['validation'],tt]).any()
            mean=donor_weights(donors[seen])@x[seen][:,markers].toarray()
            Q=basis(np.load(root/a['checkpoint'])['W'].astype(float));zt=np.asarray(x[tt]@Q.T)
            outside_t=np.asarray(x[tt][:,nonpanel]@Q[:,nonpanel].T)
            ident={k:a[k] for k in ['fold','seed','encoder','condition','epoch']};coefs={};audit=[]
            for name,train in [('seen',seen),('reserved',rr)]:
                assert not set(donors[train])&set(donors[tt])
                y=x[train][:,markers].toarray();z=np.asarray(x[train]@Q.T);w=donor_weights(donors[train])
                outside_r=np.asarray(x[train][:,nonpanel]@Q[:,nonpanel].T)
                for j,k in enumerate(markers):
                    br=blocks(y,Q[:,markers],outside_r,j);bt=blocks(yt,Q[:,markers],outside_t,j)
                    np.testing.assert_allclose(br['full'],z,atol=1e-10);np.testing.assert_allclose(bt['full'],zt,atol=1e-10)
                    for mode in br:
                        zr,ztest=(z,zt) if mode=='full' else (br[mode],bt[mode])
                        beta,b,info=affine_fit(zr,y[:,j:j+1],w);pred=(ztest@beta+b).ravel()
                        audit.append(dict(readout_set=name,gene=str(genes.gene_symbols.iloc[k]),mode=mode,**info))
                        coefs[f'{name}_{j}_{mode}_beta']=beta;coefs[f'{name}_{j}_{mode}_intercept']=b
                        for donor in meta['test_donors']:
                            use=donors[tt]==donor
                            rows.append(ident|dict(readout_set=name,mode=mode,gene=str(genes.gene_symbols.iloc[k]),donor=donor)|outcome(yt[use,j],pred[use],mean[j]))
            filename=f"f{f}_s{a['seed']}_{a['encoder']}_{a['condition']}_e{a['epoch']}"
            np.savez_compressed(out/'coefficients'/f'{filename}.npz',basis=Q,seen=seen,reserved=rr,test=tt,reference_mean=mean,**coefs)
            save(out/'coefficients'/f'{filename}_audit.json',audit)
            print(json.dumps(ident|dict(status='complete')),flush=True)
    raw=pd.DataFrame(rows);raw.to_csv(out/'scores.csv',index=False)
    reference=pd.read_csv(HERE/'readouts/scores.csv')
    reference=reference[((reference.encoder=='relu')&(reference.epoch==1600)|(reference.encoder=='pca'))&reference.condition.isin(['low','weighted'])]
    new=pd.read_csv(HERE/'output_scores/scores.csv');new['encoder']='factorial';new['epoch']=400
    new['condition']='m'+new.m.astype(str)+'_c'+new.c.astype(str)
    reference=pd.concat([reference,new],ignore_index=True);reference['mode']=reference['mode'].replace({'context':'all_context'})
    match=['fold','seed','encoder','condition','epoch','readout_set','mode','gene','donor']
    check=raw[raw['mode'].isin(['full','all_context'])].merge(reference,on=match,suffixes=('_new','_prior'),validate='one_to_one')
    assert len(check)==len(reference)==len(raw)//2
    for m in ['mse','reference_mse','bias_squared','variation_gain','amplitude','zero_penalty','separation']:
        np.testing.assert_allclose(check[m+'_new'],check[m+'_prior'],atol=2e-9,rtol=2e-9)
    save(out/'REPRODUCTION.json',dict(rows=len(check),status='passed'))
    raw['skill']=1-raw.mse/raw.reference_mse;raw['variation_skill']=raw.variation_gain/raw.reference_mse
    keys=['seed','encoder','condition','epoch','readout_set','mode'];metrics=['skill','variation_skill','mse','bias_squared']
    seeds=panels(raw,keys,metrics,'donor');seeds.to_csv(out/'seed_metrics.csv',index=False)
    z=seeds[seeds.gene.isin(['PANEL','OTHER_MARKERS','CLEC10A','CD1C'])];levels=[];changes=[]
    for key,g in z.groupby(keys[1:]+['gene']):
        ident=dict(zip(keys[1:]+['gene'],key))
        for m in metrics:levels.append(ident|dict(metric=m)|interval(g.sort_values('seed')[m]))
    group=['encoder','epoch','readout_set','mode','gene']
    for key,g in z.groupby(group):
        ident=dict(zip(group,key))
        for m in metrics:
            p=g.pivot(index='seed',columns='condition',values=m).reindex(range(5))
            effects={'weighted minus low':p.weighted-p.low} if ident['encoder']!='factorial' else {
                'whole minus uniform':p.m1_c1-p.m0_c0,'marker_at_c0':p.m1_c0-p.m0_c0,
                'other_at_m0':p.m0_c1-p.m0_c0,'interaction':p.m1_c1-p.m1_c0-p.m0_c1+p.m0_c0}
            for contrast,v in effects.items():changes.append(ident|dict(metric=m,contrast=contrast)|interval(v))
    group=['encoder','condition','epoch','readout_set','gene']
    for key,g in z.groupby(group):
        ident=dict(zip(group,key))
        for m in metrics:
            p=g.pivot(index='seed',columns='mode',values=m).reindex(range(5))
            for first,second in [('panel_peers','outside_panel'),('all_context','panel_peers'),('all_context','outside_panel')]:
                changes.append(ident|dict(metric=m,contrast=first+' minus '+second)|interval(p[first]-p[second]))
    pd.DataFrame(levels).to_csv(out/'levels.csv',index=False);pd.DataFrame(changes).to_csv(out/'contrasts.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),encoders=len(models),rows=len(rows),input_hashes=hashes))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
