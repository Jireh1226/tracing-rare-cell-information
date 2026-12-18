"""Replay unchanged original and conditional readouts on transferred codes."""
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
from common import guard,digest,save,now
from gate_audit import checkpoint_list
from allocation import basis
from followup import outcome
from summarize_gates import interval


def decode_coordinates(coordinates, basis_rows, W, b, markers, model, coef, intercept):
    raw = coordinates @ basis_rows @ W.T
    original = raw @ W[:, markers] + b[markers]
    if model == 'relu':
        original = np.maximum(original, 0)
    return {'original': original, 'conditional_affine': raw @ coef + intercept}


def run(root):
    out=root/'mechanism_v4/task_transfer_v2';out.mkdir(exist_ok=True)
    if (out/'START.json').exists():raise RuntimeError('Preserve existing task replay')
    (out/'parts').mkdir(exist_ok=True);fits=checkpoint_list(root)
    paths=[HERE/'TASK_TRANSFER_SPEC.md',Path(__file__),HERE/'allocation.py',HERE/'gate_audit.py',
           HERE/'followup.py',HERE/'summarize_gates.py',Path(guard.__code__.co_filename),
           HERE/'on_data/SUMMARY.json',HERE/'on_data/scores.csv',
           HERE/'context/summary/SUMMARY.json',HERE/'context/summary/seed_metrics.csv',
           root/'data/raw/hca_observations.csv.gz']
    paths += [root/n for n in ['results/main_fits_v1/SUMMARY.json','amendment_v2/zero/SUMMARY.json',
                               'amendment_v3/temporal/SUMMARY.json']]
    mapping={};readout={};pca={}
    for a in fits:
        f,s,m,c,e=[a[k] for k in ['fold','seed','model','condition','epoch']]
        name=f'f{f}_s{s}_{m}_{c}_e{e}'
        mapping[name]=HERE/'on_data/parts'/f'{name}_maps.npz'
        readout[name]=(root/f'amendment_v3/fold_{f}/coefficients'/f'f{f}_s{s}_{c}_{m}_e{e}.npz' if e==400 else
                       root/'amendment_v3/temporal/analysis_v2/coefficients'/f'f{f}_s{s}_{c}_e{e}.npz')
        pca[name]=root/(f'amendment_v2/zero_pca/f{f}_s{s}.npz' if c=='zero' else
                       f'results/main_fits_v1/f{f}_s{s}_d8_{c}_linear/pca_reference.npz')
        paths += [root/a['checkpoint'],mapping[name],readout[name],pca[name]]
    for f in range(3):
        data=root/f'data/processed/fold_{f}'
        paths += [data/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
        paths += [data/f'samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths};save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    donors,labels=obs.donor_id.to_numpy(),obs.AuthorCellType.to_numpy();records=[]
    prior=pd.read_csv(HERE/'on_data/scores.csv')
    for f in range(3):
        data=root/f'data/processed/fold_{f}';x=sparse.load_npz(data/'expression_log1p.npz').astype(float)
        parts=np.load(data/'partitions.npz');test=parts['test'][labels[parts['test']]=='cDC2']
        meta=json.loads((data/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        genes=pd.read_csv(data/'genes.csv',index_col=0);yt=x[test][:,markers].toarray()
        for a in [z for z in fits if z['fold']==f]:
            start=len(records);s,m,c,e=[a[k] for k in ['seed','model','condition','epoch']]
            name=f'f{f}_s{s}_{m}_{c}_e{e}'
            cp=np.load(root/a['checkpoint']);W=cp['W'].astype(float);b=cp['b'].astype(float)
            U=basis(W);V=basis(np.load(pca[name])['W'].astype(float))
            maps=np.load(mapping[name]);r=np.load(readout[name]);np.testing.assert_array_equal(r['markers'],markers)
            train=np.load(data/f'samples_seed_{s}.npz')['low']
            np.testing.assert_array_equal(maps['training_rows'],train)
            assert not set(donors[train]) & set(donors[test])
            readout_rows=r['conditional_rows'] if e==400 else r['rows']
            np.testing.assert_array_equal(readout_rows,train[labels[train]=='cDC2'])
            assert not set(donors[readout_rows]) & set(donors[test])
            np.testing.assert_allclose(np.asarray(x[train]@U.T).mean(0),maps['ae_mean'],atol=1e-10,rtol=1e-9)
            np.testing.assert_allclose(np.asarray(x[train]@V.T).mean(0),maps['pca_mean'],atol=1e-10,rtol=1e-9)
            t=np.asarray(x[test]@U.T);tp=np.asarray(x[test]@V.T)@maps['pca_to_ae']+maps['pca_to_ae_intercept']
            actual=np.asarray(x[test]@W.T)
            np.testing.assert_allclose(t@U@W.T,actual,atol=1e-9,rtol=1e-9)
            # Reproduce producer mapping errors before feeding any transferred code to a readout.
            old=prior[(prior.fold==f)&(prior.seed==s)&(prior.model==m)&(prior.condition==c)&
                      (prior.epoch==e)&(prior.population=='cDC2')&(prior.direction=='PCA_to_AE')]
            assert len(old)==len(meta['test_donors'])
            for donor in meta['test_donors']:
                use=donors[test]==donor
                expected=old[old.donor==donor].iloc[0]
                np.testing.assert_allclose(np.square(t[use]-tp[use]).mean(0).sum(),expected.mse,atol=1e-10,rtol=1e-8)
            for source,coord in [('factual',t),('transferred',tp)]:
                pred=decode_coordinates(coord,U,W,b,markers,m,r['coef'],r['intercept'])
                for donor in meta['test_donors']:
                    use=donors[test]==donor
                    for j,k in enumerate(markers):
                        for decoder,values in pred.items():
                            records.append({key:a[key] for key in ['fold','seed','model','condition','epoch']}|
                                dict(source=source,decoder=decoder,donor=donor,gene=str(genes.gene_symbols.iloc[k]))|
                                outcome(yt[use,j],values[use,j],r['mean'][j]))
            pd.DataFrame(records[start:]).to_csv(out/'parts'/f'{name}.csv',index=False)
    pd.DataFrame(records).to_csv(out/'scores.csv',index=False)
    # Additional condition comparisons of already evaluated scalar readouts.
    path=HERE/'context/summary/seed_metrics.csv';a=pd.read_csv(path);cs=[]
    metrics=['skill','variation_gain_normalized','amplitude_normalized','separation_normalized']
    for key,g in a[a.gene.isin(['PANEL','CLEC10A','CD1C'])].groupby(['model','epoch','decoder','gene']):
        ident=dict(zip(['model','epoch','decoder','gene'],key))
        for metric in metrics:
            p=g.pivot(index='seed',columns='condition',values=metric).reindex(range(5))
            for first,second in [('weighted','low'),('low','zero')]:
                cs.append(ident|dict(metric=metric,contrast=first+' minus '+second)|interval(p[first]-p[second]))
    pd.DataFrame(cs).to_csv(out/'context_condition_contrasts.csv',index=False)
    save(out/'CONTEXT_CONTRAST_RECEIPT.json',dict(input_sha256=digest(path),utc=now(),rows=len(cs)))
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),checkpoints=len(fits),rows=len(records),input_hashes=hashes,
         context_contrasts=len(cs),producer_basis_checks='Training means and held-out cDC2 code-map MSE reproduced.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):run(guard(a.root))
