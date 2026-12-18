"""Independent read-only provenance audit; completion gates all fitted states."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse

ROOT=Path('/work/rare-cell-study')

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def run(complete=False):
    base=ROOT/'mechanism_v5';folder=base/'named_correlation'
    if complete:assert json.loads((base/'NAMED_DONE.json').read_text())['status']=='complete'
    launch=json.loads((base/'NAMED_LAUNCH.json').read_text());audit=json.loads((folder/'AUDIT.json').read_text())
    assert audit['status']=='complete' and len(audit['records'])==15
    assert {(r['fold'],r['seed']) for r in audit['records']}==set(itertools.product(range(3),range(5)))
    hashes=dict(audit['input_hashes']);hashes.update(launch['input_hashes'])
    for path,h in hashes.items():assert digest(ROOT/path)==h,path
    obs=pd.read_csv(ROOT/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy();assignments={}
    for f in range(3):
        data=ROOT/f'data/processed/fold_{f}';x=sparse.load_npz(data/'expression_log1p.npz')
        genes=pd.read_csv(data/'genes.csv',index_col=0).gene_symbols.to_numpy()
        indices=np.array([np.flatnonzero(genes==n).item() for n in ['CLEC10A','CD1C']])
        part=np.load(data/'partitions.npz');pool=np.load(base/f'readout_pool/fold_{f}.npz')['n500']
        assert len(pool)==len(np.unique(pool))==500 and np.all(labels[pool]=='cDC2')
        assert not np.isin(pool,np.r_[part['validation'],part['test']]).any()
        for s in range(5):
            sample=np.load(data/f'samples_seed_{s}.npz');rows=sample['low'];selected=labels[rows]=='cDC2'
            assert len(rows)==20000 and selected.sum()==100 and not np.isin(pool,rows).any()
            path=folder/f'f{f}_s{s}_assignments.npz';a=np.load(path)
            rec=next(r for r in audit['records'] if (r['fold'],r['seed'])==(f,s))
            assert digest(path)==rec['assignment_sha256'];assignments[f,s]=rec['assignment_sha256']
            np.testing.assert_array_equal(a['rows'],rows);np.testing.assert_array_equal(a['indices'],indices)
            values=x[rows][:,indices].toarray().astype(float)
            for j in range(2):
                rng=np.random.default_rng(np.random.SeedSequence([947211,f,s,j]));expected=np.arange(len(rows))
                for d in sorted(set(donors[rows][selected])):
                    ix=np.flatnonzero(selected&(donors[rows]==d));expected[ix]=rng.permutation(ix)
                np.testing.assert_array_equal(a['draws'][j],expected)
                np.testing.assert_array_equal(expected[~selected],np.flatnonzero(~selected))
                altered=values[expected,j]
                for d in np.unique(donors[rows][selected]):
                    ix=selected&(donors[rows]==d)
                    np.testing.assert_array_equal(np.sort(values[ix,j]),np.sort(altered[ix]))
                for weights in [np.ones(len(rows)),sample['weights']]:
                    w=weights.astype(float);w/=w.sum()
                    np.testing.assert_allclose(w@values[:,j],w@altered,atol=1e-12)
                    np.testing.assert_allclose(w@(values[:,j]**2),w@(altered**2),atol=1e-10)
    report=dict(status='PASS' if complete else 'METADATA_PASS_RESULTS_PENDING',frozen_hashes=len(hashes),
        training_assignment_pairs=15,independent_RNG_streams_reproduced=30,
        donor_marginals_and_weighted_first_second_moments_preserved=True,
        common500_pool_excludes_all_relevant_low_pools=True,no_training_or_predictive_fits=True)
    if not complete:return report
    import torch
    receipt=json.loads((folder/'SUMMARY.json').read_text());assert receipt['status']=='complete'
    expected=set(itertools.product(range(3),range(5),[0,1]))
    assert len(receipt['runs'])==30 and {(r['fold'],r['seed'],r['m']) for r in receipt['runs']}==expected
    order={};rngstates={}
    for s in range(5):
        rng=np.random.default_rng(s+70000)
        order[s]=[hashlib.sha256(rng.permutation(20000).tobytes()).hexdigest() for _ in range(400)]
        rngstates[s]=rng.bit_generator.state
    for r in receipt['runs']:
        f,s,m=r['fold'],r['seed'],r['m'];path=ROOT/r['run'];old=base/f'output_loss/f{f}_s{s}_m{m}_c0'
        start=json.loads((path/'START.json').read_text());done=json.loads((path/'RESULT.json').read_text())
        assert done['status']=='complete' and done['optimizer_steps']==16000
        assert start['epochs']==400 and start['batch']==512 and start['lr']==.001
        assert start['seed']==s and start['visible_devices']=='1' and start['marker_priority']==m and start['other_priority']==0
        assert start['script_sha256']==digest(base/'output_loss.py')
        assert start['metadata']['assignment_sha256']==assignments[f,s]
        assert start['metadata']['named_spec_sha256']==digest(base/'NAMED_CORRELATION_V2_SPEC.md')
        assert digest(path/'checkpoint_0400.npz')==done['checkpoint_sha256']
        for epoch in [0,25,100,200,400]:
            assert (path/f'checkpoint_{epoch:04d}.npz').exists() and (path/f'state_{epoch:04d}.pt').exists()
        initial=np.load(path/'checkpoint_0000.npz');factual=np.load(old/'checkpoint_0000.npz');end=np.load(path/'checkpoint_0400.npz')
        for key in ['W','b']:np.testing.assert_array_equal(initial[key],factual[key])
        assert json.loads((path/'ORDER_HASHES.json').read_text())==order[s]==json.loads((old/'ORDER_HASHES.json').read_text())
        state=torch.load(path/'state_0400.pt',map_location='cpu',weights_only=False)
        assert state['epoch']==400 and state['order_rng']==rngstates[s]
        for key in ['W','b']:
            assert np.isfinite(end[key]).all();np.testing.assert_array_equal(state['model'][key].numpy(),end[key])
        assert len(state['optimizer']['state'])==2
        for opt in state['optimizer']['state'].values():
            assert float(opt['step'])==16000 and torch.isfinite(opt['exp_avg']).all() and torch.isfinite(opt['exp_avg_sq']).all()
        for g in state['optimizer']['param_groups']:
            assert g['lr']==.001 and g['weight_decay']==0 and tuple(g['betas'])==(.9,.999) and g['eps']==1e-8
    assert all(digest(ROOT/p)==h for p,h in hashes.items())
    report.update(terminal_models_and_optimizer_states=30,factual_initializations_matched=30,
        regenerated_order_hashes_checked=12000,terminal_steps_each=16000)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--complete',action='store_true');args=p.parse_args()
    print(json.dumps(run(args.complete),indent=2))
