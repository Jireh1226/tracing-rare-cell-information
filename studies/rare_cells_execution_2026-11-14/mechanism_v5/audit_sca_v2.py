"""Fresh training-only numerical gate; no classifier or test expression."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from scipy.stats import beta
from threadpoolctl import threadpool_limits
from sca_v2 import rank_statistics, effective_tests, neighborhood_logp, corrected, audit_seed
from common import guard, digest, save, now


def main(root):
    folder=root/'mechanism_v5';out=folder/'sca_v2_audit';out.mkdir(exist_ok=False)
    paths=[Path(__file__),folder/'sca_v2.py',folder/'SCA_V2_SPEC.md',root/'scripts/sca_reference.py']
    for f in range(3):
        paths += [root/f'data/processed/fold_{f}/expression_log1p.npz']
        paths += [root/f'data/processed/fold_{f}/samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    save(out/'START.json',dict(utc=now(),input_hashes=hashes,scope='training expression only'))
    clock=time.monotonic();cpu=time.process_time();records=[]
    for f in range(3):
        data=root/f'data/processed/fold_{f}';matrix=sparse.load_npz(data/'expression_log1p.npz')
        for s in range(5):
            pools=np.load(data/f'samples_seed_{s}.npz')
            for ci,condition in enumerate(['low','high']):
                ranks,var=rank_statistics(matrix[pools[condition]].toarray())
                exponent,estimate,mins=effective_tests(ranks,var,audit_seed(f,s,ci,0))
                arrays=dict(estimate_rows=estimate,estimate_minp=mins)
                record=dict(fold=f,seed=s,condition=condition,exponent=exponent,rates={})
                for stream,replace in [(1,False),(2,True)]:
                    rng=audit_seed(f,s,ci,stream)
                    draws=(rng.integers(0,len(ranks),size=(5000,6)) if replace else
                           np.stack([rng.choice(len(ranks),6,replace=False) for _ in range(5000)]))
                    minimum=[]
                    for start in range(0,len(draws),500):
                        lp,_=neighborhood_logp(ranks,var,draws[start:start+500]);minimum.extend(np.exp(lp.min(1)))
                    minimum=np.asarray(minimum);p=corrected(minimum,exponent)
                    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
                    arrays[f'gate{stream}_rows']=draws;arrays[f'gate{stream}_minp']=minimum
                    counts={str(a):int(np.sum(p<=a)) for a in [.001,.01,.05,.1,.5]}
                    hits=counts['0.05'];upper=1. if hits==5000 else float(beta.ppf(1-.05/30,hits+1,5000-hits))
                    record['rates'][str(stream)]=dict(replacement=replace,counts=counts,trials=5000,
                        upper_05_simultaneous=upper,rates={a:c/5000 for a,c in counts.items()})
                record['passed']=record['rates']['1']['upper_05_simultaneous']<=.06
                file=out/f'f{f}_s{s}_{condition}.npz';np.savez_compressed(file,**arrays)
                record['arrays_sha256']=digest(file);records.append(record)
                save(out/'PROGRESS.json',dict(utc=now(),completed=len(records),total=30,
                    cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-clock))
                print(json.dumps(record),flush=True)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='passed' if all(r['passed'] for r in records) else 'failed',
        utc=now(),records=records,input_hashes=hashes,cpu_seconds=time.process_time()-cpu,
        wall_seconds=time.monotonic()-clock,classification_outcomes_observed=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):main(guard(p.parse_args().root))
