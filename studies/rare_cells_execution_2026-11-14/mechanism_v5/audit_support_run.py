"""Independent read-only support-grid provenance audit; no fitting imports."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def run(root,metadata_only=False):
    root=Path(root).resolve()
    assert str(root)=='/work/rare-cell-study'
    base=root/'mechanism_v5';folder=base/'support_mass'
    if not metadata_only:
        assert json.loads((base/'SUPPORT_DONE.json').read_text())['status']=='complete'
    launch=json.loads((base/'SUPPORT_LAUNCH.json').read_text())
    audit=json.loads((folder/'POOL_AUDIT.json').read_text())
    assert audit['status']=='complete' and audit['expression_read'] is False
    hashes=dict(audit['input_hashes']);hashes.update(launch['input_hashes'])
    deferred=[];verified=0
    for path,wanted in hashes.items():
        if metadata_only and Path(path).name=='expression_log1p.npz':
            deferred.append(path);continue
        assert digest(root/path)==wanted,path;verified+=1
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    expected_pools=set(itertools.product(range(3),range(5)))
    assert len(audit['runs'])==15 and {(r['fold'],r['seed']) for r in audit['runs']}==expected_pools
    pools={};pool_report=[]
    for r in audit['runs']:
        f,s=r['fold'],r['seed'];path=folder/f'f{f}_s{s}_rows.npz'
        assert digest(path)==r['rows_sha256']
        arrays=np.load(path);data=root/f'data/processed/fold_{f}'
        samples=np.load(data/f'samples_seed_{s}.npz');part=np.load(data/'partitions.npz')
        small=samples['low'][labels[samples['low']]=='cDC2']
        background=samples['high'][labels[samples['high']]!='cDC2']
        assert len(small)==100 and len(background)==19000
        forbidden=np.r_[part['probe'],part['validation'],part['test']]
        for support in [100,1000]:
            rows=arrays[f'support{support}'];assert len(rows)==20000
            np.testing.assert_array_equal(rows[:19000],background)
            assert np.all(labels[rows[:19000]]!='cDC2') and np.all(labels[rows[19000:]]=='cDC2')
            assert not np.isin(rows,forbidden).any() and np.isin(rows,part['train']).all()
            target,count=np.unique(rows[19000:],return_counts=True)
            assert len(target)==support
            if support==100:
                np.testing.assert_array_equal(np.sort(target),np.sort(small));assert np.all(count==10)
            else:
                assert np.all(count==1) and set(small)<=set(target)
            for donor in np.unique(donors[small]):
                assert np.sum(donors[rows[19000:]]==donor)==10*np.sum(donors[small]==donor)
        np.testing.assert_array_equal(donors[arrays['support100']],donors[arrays['support1000']])
        actual_mass={}
        for label,mass in [('005',.005),('05',.05)]:
            w=arrays['mass'+label].astype(float);assert len(w)==20000 and np.all(w>0)
            expected=np.r_[np.full(19000,.995/.95 if label=='005' else 1.),np.full(1000,.1 if label=='005' else 1.)]
            np.testing.assert_allclose(w,expected,atol=6e-8,rtol=1e-7)
            np.testing.assert_allclose(w.mean(),1.,atol=2e-7)
            share=w[19000:].sum()/w.sum();np.testing.assert_allclose(share,mass,atol=2e-8)
            actual_mass[label]=float(share)
        pools[f,s]=dict(path=path,arrays=arrays,rows_sha256=r['rows_sha256'])
        pool_report.append(dict(fold=f,seed=s,distinct_target_counts=[100,1000],
            same_19000_background=True,exact_tenfold_donor_quotas=True,target_loss_shares=actual_mass))
    report=dict(status='METADATA_PASS' if metadata_only else 'PASS',metadata_only=metadata_only,
        verified_hashes=verified,deferred_expression_hashes=deferred,pool_pairs=15,pools=pool_report,
        no_predictive_fits_or_training=True)
    if metadata_only:return report
    import torch
    result=json.loads((folder/'SUMMARY.json').read_text())
    expected=set(itertools.product(range(3),range(5),[100,1000],['005','05']))
    assert result['status']=='complete' and len(result['runs'])==60
    assert {(r['fold'],r['seed'],r['support'],r['mass']) for r in result['runs']}==expected
    expected_orders={};expected_rng={}
    for seed in range(5):
        rng=np.random.default_rng(seed+70000);orders=[]
        for epoch in range(400):orders.append(hashlib.sha256(rng.permutation(20000).tobytes()).hexdigest())
        expected_orders[seed]=orders;expected_rng[seed]=rng.bit_generator.state
    first={};model_rows=[]
    spec_hash=digest(base/'SUPPORT_MASS_SPEC.md')
    for r in result['runs']:
        f,s,n,m=r['fold'],r['seed'],r['support'],r['mass'];path=root/r['run']
        start=json.loads((path/'START.json').read_text());done=json.loads((path/'RESULT.json').read_text())
        assert done['status']=='complete' and done['optimizer_steps']==16000
        assert start['epochs']==400 and start['batch']==512 and start['lr']==.001
        assert start['seed']==s and start['visible_devices']=='1'
        assert start['marker_priority']==start['other_priority']==1
        metadata=start['metadata']
        assert (metadata['fold'],metadata['seed'],metadata['support'],metadata['mass'])==(f,s,n,m)
        assert metadata['support_spec_sha256']==spec_hash and metadata['rows_sha256']==pools[f,s]['rows_sha256']
        assert start['script_sha256']==digest(base/'output_loss.py')
        assert digest(path/'checkpoint_0400.npz')==done['checkpoint_sha256']
        for epoch in [0,25,100,200,400]:
            assert (path/f'checkpoint_{epoch:04d}.npz').exists() and (path/f'state_{epoch:04d}.pt').exists()
        initial=np.load(path/'checkpoint_0000.npz');end=np.load(path/'checkpoint_0400.npz')
        assert initial['W'].shape==(8,2000) and initial['b'].shape==(2000,)
        assert np.isfinite(end['W']).all() and np.isfinite(end['b']).all()
        if (f,s) not in first:first[f,s]={key:initial[key].copy() for key in ['W','b']}
        for key in ['W','b']:np.testing.assert_array_equal(initial[key],first[f,s][key])
        orders=json.loads((path/'ORDER_HASHES.json').read_text());assert orders==expected_orders[s]
        state=torch.load(path/'state_0400.pt',map_location='cpu',weights_only=False)
        assert state['epoch']==400 and state['order_rng']==expected_rng[s]
        for key in ['W','b']:np.testing.assert_array_equal(state['model'][key].numpy(),end[key])
        states=state['optimizer']['state'];assert len(states)==2
        for optimizer in states.values():
            assert float(optimizer['step'])==16000
            assert torch.isfinite(optimizer['exp_avg']).all() and torch.isfinite(optimizer['exp_avg_sq']).all()
        for group in state['optimizer']['param_groups']:
            assert group['lr']==.001 and group['weight_decay']==0
            assert tuple(group['betas'])==(.9,.999) and group['eps']==1e-8
        model_rows.append(dict(fold=f,seed=s,support=n,mass=m,optimizer_steps=16000,
                              checkpoint_sha256=done['checkpoint_sha256']))
    assert all(digest(root/path)==wanted for path,wanted in hashes.items())
    report.update(encoders=60,paired_initializations=15,regenerated_epoch_order_hashes=60*400,
                  final_optimizer_and_model_states_checked=60,runs=model_rows,
                  scope='All provenance, row arithmetic, pairing and terminal optimizer states; no training replay.')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True)
    parser.add_argument('--metadata-only',action='store_true');args=parser.parse_args()
    print(json.dumps(run(args.root,args.metadata_only),indent=2))
