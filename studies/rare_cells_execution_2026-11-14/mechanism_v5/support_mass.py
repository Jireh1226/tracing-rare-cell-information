"""Matched distinct-support/loss-mass factorial; metadata audit precedes fitting."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from scipy import sparse
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from output_loss import fit
from common import guard,save,digest,now


def make_rows(low,high,eligible,labels,donors,seed):
    small=np.asarray(low)[labels[low]=='cDC2'];background=np.asarray(high)[labels[high]!='cDC2']
    assert len(small)==100 and len(background)==19000
    assert set(small)<=set(high)
    rng=np.random.default_rng(seed);one=[];many=[];counts={}
    for donor in sorted(set(donors[small])):
        target=small[donors[small]==donor]
        candidates=np.asarray(eligible)[(labels[eligible]=='cDC2')&(donors[eligible]==donor)&~np.isin(eligible,small)]
        need=9*len(target)
        assert len(candidates)>=need,(donor,len(candidates),need)
        unique=np.r_[target,rng.choice(candidates,need,replace=False)]
        one.extend(np.tile(target,10));many.extend(rng.permutation(unique))
        counts[str(donor)]=dict(original_unique=len(target),slots=10*len(target),available_extra=len(candidates))
    rows={100:np.r_[background,one].astype(int),1000:np.r_[background,many].astype(int)}
    assert len(rows[100])==len(rows[1000])==20000
    np.testing.assert_array_equal(donors[rows[100][19000:]],donors[rows[1000][19000:]])
    assert len(set(rows[100]))==19100 and len(set(rows[1000]))==20000
    assert set(rows[100][19000:])<=set(rows[1000][19000:])
    assert all(n==10 for n in np.unique(rows[100][19000:],return_counts=True)[1])
    return rows,counts


def weights(mass):
    result=np.ones(20000,dtype=np.float32)
    if mass==.005:
        result[:19000]=.995/.95;result[19000:]=.1
    else:assert mass==.05
    np.testing.assert_allclose(result.mean(),1,atol=2e-7)
    np.testing.assert_allclose(result[19000:].sum()/result.sum(),mass,atol=2e-8)
    return result


def audit(root):
    out=HERE/'support_mass';out.mkdir(exist_ok=True)
    assert not (out/'POOL_AUDIT.json').exists(),'Preserve prior pool audit'
    obs_path=root/'data/raw/hca_observations.csv.gz'
    obs=pd.read_csv(obs_path,index_col=0,low_memory=False);labels=obs.AuthorCellType.to_numpy();donors=obs.donor_id.to_numpy()
    paths=[obs_path,Path(__file__),HERE/'SUPPORT_MASS_SPEC.md',Path(fit.__code__.co_filename)]
    records=[]
    for fold in range(3):
        data=root/f'data/processed/fold_{fold}';part=np.load(data/'partitions.npz')
        for seed in range(5):
            sample=np.load(data/f'samples_seed_{seed}.npz')
            rr,counts=make_rows(sample['low'],sample['high'],part['train'],labels,donors,71231+fold*100+seed)
            forbidden=np.r_[part['probe'],part['validation'],part['test']]
            for v in rr.values():assert not np.isin(v,forbidden).any()
            np.savez_compressed(out/f'f{fold}_s{seed}_rows.npz',support100=rr[100],support1000=rr[1000],
                mass005=weights(.005),mass05=weights(.05))
            records.append(dict(fold=fold,seed=seed,donor_counts=counts,
                rows_sha256=digest(out/f'f{fold}_s{seed}_rows.npz')))
            paths.append(data/f'samples_seed_{seed}.npz')
        paths += [data/n for n in ['partitions.npz','manifest.json']]
    save(out/'POOL_AUDIT.json',dict(utc=now(),status='complete',expression_read=False,runs=records,
        input_hashes={str(p.relative_to(root)):digest(p) for p in paths}))
    print(json.dumps(dict(status='complete',paired_pools=len(records),expression_read=False)))


def run(root):
    assert torch.cuda.is_available() and __import__('os').environ.get('CUDA_VISIBLE_DEVICES')=='1'
    assert json.loads((HERE/'readout_budget/summary/SUMMARY.json').read_text())['status']=='complete'
    out=HERE/'support_mass';audit_record=json.loads((out/'POOL_AUDIT.json').read_text())
    assert audit_record['status']=='complete'
    assert not (out/'START.json').exists(),'Preserve prior fit attempt'
    assert all(digest(root/p)==h for p,h in audit_record['input_hashes'].items())
    for r in audit_record['runs']:
        assert digest(out/f"f{r['fold']}_s{r['seed']}_rows.npz")==r['rows_sha256']
    torch.set_num_threads(2);torch.set_num_interop_threads(2);torch.cuda.set_per_process_memory_fraction(.25)
    save(out/'START.json',dict(utc=now(),spec_sha256=digest(HERE/'SUPPORT_MASS_SPEC.md'),
        audit_sha256=digest(out/'POOL_AUDIT.json'),fitter_sha256=digest(Path(fit.__code__.co_filename))))
    runs=[]
    for fold in range(3):
        data=root/f'data/processed/fold_{fold}';x=sparse.load_npz(data/'expression_log1p.npz')
        part=np.load(data/'partitions.npz');val=x[part['validation']].toarray()
        meta=json.loads((data/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        for seed in range(5):
            arrays=np.load(out/f'f{fold}_s{seed}_rows.npz');pair=[]
            for support in [100,1000]:
                train=x[arrays[f'support{support}']].toarray()
                for mass in ['005','05']:
                    dest=out/f'f{fold}_s{seed}_support{support}_mass{mass}'
                    metadata=dict(fold=fold,seed=seed,support=support,mass=mass,
                        support_spec_sha256=digest(HERE/'SUPPORT_MASS_SPEC.md'),
                        rows_sha256=digest(out/f'f{fold}_s{seed}_rows.npz'))
                    fit(train,val,arrays['mass'+mass],markers,seed,1,1,dest,metadata,
                        gate=out/'TIMING_GATE.json' if not runs else None)
                    if pair:
                        for key in ['W','b']:
                            np.testing.assert_array_equal(np.load(dest/'checkpoint_0000.npz')[key],np.load(pair[0]/'checkpoint_0000.npz')[key])
                        assert json.loads((dest/'ORDER_HASHES.json').read_text())==json.loads((pair[0]/'ORDER_HASHES.json').read_text())
                    pair.append(dest);runs.append(metadata|dict(run=str(dest.relative_to(root))))
                    save(out/'PROGRESS.json',dict(utc=now(),completed=len(runs),total=60,runs=runs))
    assert all(digest(root/p)==h for p,h in audit_record['input_hashes'].items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),runs=runs))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('mode',choices=['audit','run'])
    a=p.parse_args();(audit if a.mode=='audit' else run)(guard(a.root))
