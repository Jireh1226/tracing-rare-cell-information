"""Numerical-gated SCA secondary representations, preserving all v1 work."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy import sparse
from threadpoolctl import threadpool_limits
from sca_v2_fit import fit_sca
from common import guard,digest,save,now


def run(root,timing_only):
    process_start=time.process_time()
    folder=root/'mechanism_v5';gatepath=folder/'sca_v2_audit/SUMMARY.json'
    gate=json.loads(gatepath.read_text());assert gate['status']=='passed'
    assert all(digest(root/p)==h for p,h in gate['input_hashes'].items())
    # The audited numerical module is unchanged; fitting orchestration is separate.
    old=json.loads((root/'results/sca_fits_v1/SUMMARY.json').read_text())
    previous=float(old['cpu_seconds'])
    # V1 gate fits are included in cpu_seconds; add a conservative ten-minute
    # allowance for all old numerical diagnostics/fixtures not timed separately.
    prior_charge=previous+600+float(gate['cpu_seconds'])
    selection=root/'results/width_selection_v1/SUMMARY.json'
    widths=json.loads(selection.read_text())['folds']
    out=folder/'sca_v2_fits';out.mkdir(exist_ok=True)
    paths=[Path(__file__),folder/'sca_v2.py',folder/'sca_v2_fit.py',folder/'SCA_V2_SPEC.md',root/'scripts/sca_reference.py',gatepath,selection]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    if timing_only:
        assert not (out/'START.json').exists();save(out/'START.json',dict(utc=now(),input_hashes=hashes,prior_cpu_charge=prior_charge))
        jobs=[(0,0,'low',role,w) for role,w in zip(['primary','sensitivity'],widths[0]['selected_widths'])]
        records=[]
    else:
        timing=json.loads((out/'TIMING_GATE.json').read_text());assert timing['passed']
        start=json.loads((out/'START.json').read_text());assert start['input_hashes']==hashes
        assert not (out/'GRID_START.json').exists();save(out/'GRID_START.json',dict(utc=now()))
        records=timing['records'];done={(r['fold'],r['seed'],r['condition'],r['role']) for r in records}
        jobs=[(f,s,c,role,w) for f in range(3) for s in range(5) for c in ['low','high']
              for role,w in zip(['primary','sensitivity'],widths[f]['selected_widths']) if (f,s,c,role) not in done]
    prior_timing=0. if timing_only else float(timing['timing_cpu_seconds'])
    used=prior_charge+prior_timing+time.process_time()-process_start
    matrix=None;last_fold=None
    for f,s,c,role,w in jobs:
        reserve=60+1.5*max([r['cpu_seconds'] for r in records] or [120.])
        if used+reserve>=14400:
            save(out/'SUMMARY.json',dict(status='cap_reached_no_readouts',cpu_charge=used,records=records));return
        if f!=last_fold:
            matrix=sparse.load_npz(root/f'data/processed/fold_{f}/expression_log1p.npz');last_fold=f
        sample=root/f'data/processed/fold_{f}/samples_seed_{s}.npz';rows=np.load(sample)[c]
        rec=next(r for r in gate['records'] if (r['fold'],r['seed'],r['condition'])==(f,s,c))
        arrays=folder/f'sca_v2_audit/f{f}_s{s}_{c}.npz';assert digest(arrays)==rec['arrays_sha256']
        loading,info=fit_sca(matrix[rows].toarray(),w,rec['exponent'])
        name=f'f{f}_s{s}_{c}_{role}';dest=out/name;dest.mkdir(exist_ok=False)
        np.savez_compressed(dest/'loadings.npz',loadings=loading)
        item=dict(fold=f,seed=s,condition=c,role=role,**info,
            loadings_path=str((dest/'loadings.npz').relative_to(root)),loadings_sha256=digest(dest/'loadings.npz'),
            sample_sha256=digest(sample),audit_arrays_sha256=rec['arrays_sha256'])
        save(dest/'RESULT.json',item);records.append(item)
        used=prior_charge+prior_timing+time.process_time()-process_start
        save(out/'PROGRESS.json',dict(utc=now(),completed=len(records),planned=60,cpu_charge=used))
        print(json.dumps(dict(completed=len(records),name=name,cpu_charge=used)),flush=True)
    assert all(digest(root/p)==h for p,h in hashes.items())
    assert all(digest(root/p)==h for p,h in gate['input_hashes'].items())
    process_used=time.process_time()-process_start
    used=prior_charge+prior_timing+process_used
    if timing_only:
        estimate=prior_charge+1.5*60*max(process_used/2,max(r['cpu_seconds'] for r in records))
        save(out/'TIMING_GATE.json',dict(passed=estimate<=14400,estimated_cpu_charge=estimate,
            cap=14400,records=records,timing_cpu_seconds=process_used,classification_outcomes_observed=False))
    else:
        assert len(records)==60
        save(out/'SUMMARY.json',dict(status='complete' if used<=14400 else 'cap_reached_no_readouts',utc=now(),records=records,input_hashes=hashes,
            cpu_charge=used,classification_outcomes_observed=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--timing',action='store_true');args=p.parse_args()
    with threadpool_limits(limits=2):run(guard(args.root),args.timing)
