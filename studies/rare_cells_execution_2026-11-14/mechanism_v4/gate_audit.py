"""Saved-network interventions. No model fitting or original artifact writes."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'amendment_v2'))
sys.path.insert(0, str(HERE.parent / 'amendment_v3'))
from common import digest, guard, now, save
from assays import donor_weights
from expression_components import components


def source_terms(x, W, b, markers):
    """Exact direct and signed cross-gene terms for nonnegative inputs."""
    W = np.asarray(W, dtype=float)
    b = np.asarray(b, dtype=float)[markers]
    truth = x[:, markers].toarray() if sparse.issparse(x) else x[:, markers]
    gram = W.T @ W[:, markers]
    diag = gram[markers, np.arange(len(markers))].copy()
    gram[markers, np.arange(len(markers))] = 0.
    positive = np.asarray(x @ np.maximum(gram, 0))
    negative = np.asarray(x @ np.minimum(gram, 0))
    context = positive + negative
    direct = np.asarray(truth) * diag
    pre = np.asarray(x @ W.T) @ W[:, markers] + b
    np.testing.assert_allclose(pre, direct + context + b, atol=2e-10, rtol=2e-10)
    assert (direct >= -1e-12).all() and (positive >= -1e-12).all()
    assert (negative <= 1e-12).all()
    return dict(y=np.asarray(truth), direct=direct, context=context,
                positive=positive, negative=negative, bias=b, pre=pre,
                coefficient=diag, cross_gram=gram)


def factorial(direct, context, bias, transform, mean_context):
    h = (lambda t: np.maximum(t, 0)) if transform == 'relu' else (lambda t: t)
    shape = direct.shape
    pred = dict(full=h(direct+context+bias), self=h(direct+bias),
                context=h(context+bias), bias=np.broadcast_to(h(bias), shape),
                no_bias=h(direct+context), mean_context=h(direct+mean_context+bias))
    interaction = pred['full']-pred['self']-pred['context']+pred['bias']
    if transform == 'identity':
        np.testing.assert_allclose(interaction, 0, atol=1e-11, rtol=0)
    return pred, interaction


def summary_row(y, d, c, cp, cn, b, predictions, interaction, ref):
    """One factual stratum; all interventions evaluated on identical rows."""
    y, d, c = np.asarray(y), np.asarray(d), np.asarray(c)
    assert len(y) > 0
    pre, sp = d+c+b, d+b
    row = dict(n=len(y), n_positive=int((y>0).sum()), n_zero=int((y==0).sum()),
        mean_truth=float(y.mean()), truth_variance=float(y.var()),
        direct_mean=float(d.mean()), context_mean=float(c.mean()),
        context_positive_mean=float(cp.mean()), context_negative_mean=float(cn.mean()),
        cancellation_mean=float(np.minimum(cp, -cn).mean()), bias=float(b),
        pre_mean=float(pre.mean()), pre_std=float(pre.std()),
        gate_open=float((pre>0).mean()), context_gate_open=float((c+b>0).mean()),
        self_closed_full_open=float(((sp<=0)&(pre>0)).mean()),
        self_open_full_closed=float(((sp>0)&(pre<=0)).mean()),
        context_closed_full_open=float(((c+b<=0)&(pre>0)).mean()),
        positive_context_closed=float(((y==0)&(b<0)&(c>0)&(pre<=0)).mean()),
        positive_context_open=float(((y==0)&(b<0)&(c>0)&(pre>0)).mean()),
        zero_positive_context_nonnegative_bias=float(((y==0)&(b>=0)&(c>0)).mean()),
        positive_target_context_open=float(((y>0)&(c+b>0)).mean()),
        prediction_interaction_mean=float(interaction.mean()),
        prediction_interaction_abs=float(np.abs(interaction).mean()),
        prediction_interaction_share=float((np.abs(interaction)>1e-10).mean()),
        reference_mse=float(np.square(y-ref).mean()))
    for name, p in predictions.items():
        row[name+'_mse'] = float(np.square(p-y).mean())
    row['context_error_benefit'] = row['self_mse']-row['full_mse']
    row['direct_error_benefit'] = row['context_mse']-row['full_mse']
    row['context_mean_error_benefit'] = row['mean_context_mse']-row['full_mse']
    row['bias_error_benefit'] = row['no_bias_mse']-row['full_mse']
    row['loss_interaction'] = row['full_mse']-row['self_mse']-row['context_mse']+row['bias_mse']
    row['context_covariance'] = float(np.mean((c-c.mean())*(y-y.mean())))
    row['context_variance'] = float(c.var())
    for name in ['full', 'self', 'context']:
        p = predictions[name]
        v = components(y, p)
        row.update({name+'_'+k: v[k] for k in
                    ['variation_gain', 'amplitude', 'zero_penalty', 'separation']})
        row[name+'_bias_squared'] = float((p.mean()-y.mean())**2)
        np.testing.assert_allclose(row[name+'_mse'], y.var()-v['variation_gain']+
                                   row[name+'_bias_squared'], atol=1e-9)
    if np.all(y==0):
        np.testing.assert_allclose(predictions['full'], predictions['context'], atol=1e-12)
        np.testing.assert_allclose(predictions['self'], predictions['bias'], atol=1e-12)
        np.testing.assert_allclose(interaction, 0, atol=1e-12)
    # Direct input is nonnegative; adding it cannot close the context-only gate.
    assert not np.any((c+b>1e-10)&(pre < -1e-10))
    return row


def checkpoint_list(root):
    fixed = []
    for path in ['results/main_fits_v1/SUMMARY.json', 'amendment_v2/zero/SUMMARY.json']:
        fixed += json.loads((root/path).read_text())['fits']
    fits = [a | dict(epoch=400, checkpoint=a['run']+'/checkpoint_0400.npz')
            for a in fixed if a['width']==8]
    late = json.loads((root/'amendment_v3/temporal/SUMMARY.json').read_text())
    assert late['status']=='complete'
    fits += [a | dict(epoch=1600, checkpoint=a['run']+'/checkpoint_1600.npz')
             for a in late['fits']]
    assert len(fits)==180
    keys = [(a['fold'],a['seed'],a['model'],a['condition'],a['epoch']) for a in fits]
    assert len(set(keys))==len(keys)
    expected={(f,s,m,c,e) for f in range(3) for s in range(5)
              for c in ['high','low','weighted','zero']
              for e in [400,1600] for m in (['relu','linear'] if e==400 else ['relu'])}
    assert set(keys)==expected
    return sorted(fits, key=lambda a:(a['fold'],a['epoch'],a['seed'],a['model'],a['condition']))


def run(root, fold):
    out = root/'mechanism_v4'/f'fold_{fold}'
    out.mkdir(parents=True, exist_ok=True)
    if (out/'START.json').exists():
        raise RuntimeError('Preserve existing started audit; use reviewed resume, not overwrite')
    (out/'parts').mkdir(exist_ok=True)
    start = time.monotonic()
    paths = [HERE/'SPEC.md', Path(__file__), root/'data/raw/hca_observations.csv.gz',
        root/'results/main_fits_v1/SUMMARY.json', root/'amendment_v2/zero/SUMMARY.json',
        root/'amendment_v3/temporal/SUMMARY.json',
        Path(components.__code__.co_filename), Path(donor_weights.__code__.co_filename),
        Path(guard.__code__.co_filename)]
    data = root/f'data/processed/fold_{fold}'
    paths += [data/n for n in ['expression_log1p.npz','partitions.npz','manifest.json',
                               'genes.csv','training_reference_mean.npy']]
    paths += [data/f'samples_seed_{s}.npz' for s in range(5)]
    fits = [a for a in checkpoint_list(root) if a['fold']==fold]
    paths += [root/a['checkpoint'] for a in fits]
    hashes = {str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json', dict(utc=now(), status='running', input_hashes=hashes,
                               checkpoints=len(fits)))
    obs = pd.read_csv(root/'data/raw/hca_observations.csv.gz', index_col=0, low_memory=False)
    labels, donors = obs.AuthorCellType.to_numpy(), obs.donor_id.to_numpy()
    x = sparse.load_npz(data/'expression_log1p.npz').astype(float)
    part = np.load(data/'partitions.npz')
    meta = json.loads((data/'manifest.json').read_text())
    markers = np.array(meta['panel_local']['cDC2'])
    genes = pd.read_csv(data/'genes.csv', index_col=0)
    test = part['test']
    xt = x[test]
    mean_all = np.load(data/'training_reference_mean.npy')
    group = np.where(labels=='cDC2','cDC2',np.where(labels=='Pre-cDC','Pre-cDC','other'))
    rows = []
    manifest = []
    for fit in fits:
        begin=len(rows)
        checkpoint = root/fit['checkpoint']
        raw = np.load(checkpoint)
        W, b = raw['W'].astype(float), raw['b'].astype(float)
        terms = source_terms(xt, W, b, markers)
        mean_context = mean_all @ terms['cross_gram']
        refs = {}
        low = np.load(data/f"samples_seed_{fit['seed']}.npz")['low']
        for population in ['cDC2','Pre-cDC','other']:
            rr = low[labels[low]=='cDC2'] if population=='cDC2' else part['train'][group[part['train']]==population]
            assert len(rr)>0 and not np.isin(rr, test).any()
            if population=='cDC2': assert len(rr)==100
            refs[population] = donor_weights(donors[rr]) @ x[rr][:,markers].toarray()
        for transform in (['relu'] if fit['model']=='relu' else ['identity','relu']):
            pred, interaction = factorial(terms['direct'], terms['context'], terms['bias'],
                                           transform, mean_context)
            for donor in meta['test_donors']:
                for population in ['cDC2','Pre-cDC','other']:
                    population_mask = (donors[test]==donor)&(group[test]==population)
                    for j, marker in enumerate(markers):
                        for subset in ['all','positive','zero']:
                            mask = population_mask.copy()
                            if subset=='positive': mask &= terms['y'][:,j]>0
                            if subset=='zero': mask &= terms['y'][:,j]==0
                            identity = {k:fit[k] for k in ['fold','seed','model','condition','epoch']}
                            identity.update(transform=transform, gate_applies=transform=='relu',
                                donor=donor, population=population,
                                gene=str(genes.gene_symbols.iloc[marker]),gene_id=str(genes.index[marker]),
                                subset=subset, direct_coefficient=float(terms['coefficient'][j]))
                            if not mask.any():
                                rows.append(identity | dict(n=0,n_positive=0,n_zero=0))
                                continue
                            result = summary_row(terms['y'][mask,j],terms['direct'][mask,j],
                                terms['context'][mask,j],terms['positive'][mask,j],terms['negative'][mask,j],
                                terms['bias'][j],{n:p[mask,j] for n,p in pred.items()},interaction[mask,j],
                                refs[population][j])
                            rows.append(identity | result)
        manifest.append({k:fit[k] for k in ['fold','seed','model','condition','epoch','checkpoint']})
        name=f"s{fit['seed']}_{fit['model']}_{fit['condition']}_e{fit['epoch']}"
        pd.DataFrame(rows[begin:]).to_csv(out/'parts'/f'{name}.csv',index=False)
        save(out/'PROGRESS.json',dict(utc=now(),completed=len(manifest),checkpoints=manifest))
        print(json.dumps(manifest[-1] | dict(status='analyzed')), flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out/'donor_gates.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items()), 'An input changed'
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),seconds=time.monotonic()-start,
        rows=len(table),empty_strata=int((table.n==0).sum()),small_strata=int(((table.n>0)&(table.n<5)).sum()),
        checkpoints=manifest,input_hashes=hashes,output_sha256=digest(out/'donor_gates.csv')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=range(3),required=True)
    args=p.parse_args()
    root=guard(args.root)
    try:
        with threadpool_limits(limits=2):
            run(root,args.fold)
    except Exception as error:
        fail=root/'mechanism_v4'/f'fold_{args.fold}'/'FAILURE.json'
        if not fail.exists(): save(fail,dict(utc=now(),type=type(error).__name__,error=str(error)))
        raise
