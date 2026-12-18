"""One fixed 24-fit development screen; no original-hypothesis inference."""
import argparse
import json
import multiprocessing
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT=Path('/work/rare-cell-study')
OUT=ROOT/'h1_followup_2026-11-16'
OLD=ROOT/'primary_resolution_2026-11-15'
sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits
from build_raw_cache import sha256,save_json
from study_core import dimensionality
from train_ae import fit_ae
from audit_pairing import aligned_low

SEEDS=list(range(10000,10008))
CACHE={}
LIMIT=None


def load(p): return json.loads(Path(p).read_text())


def verify(lock):
    for p,h in lock['hashes'].items():
        assert sha256(ROOT/p)==h,p


def prepare():
    assert Path.cwd().resolve()==ROOT and ROOT.stat().st_uid==os.getuid()
    assert not (OUT/'PILOT_LOCK.json').exists()
    oldlock=load(OLD/'LOCK.json'); audit=load(OUT/'PAIRING_AUDIT.json')
    assert audit['status']=='PASS' and audit['sample_pairs']==120
    assert load(OLD/'INDEPENDENT_AUDIT.json')['status']=='PASS'
    assert sha256(OLD/'analysis/RESULTS.json')=='424035c083b5677681dcaf4e01ae09439b24b4097d9c7b85a1e77d60c9847cd0'
    fits={(r['fold'],r['seed'],r['condition']):r for r in load(OLD/'FITS_DONE.json')['fits']}
    paths=[OUT/'PILOT_SPEC.md',OUT/'run_pilot.py',OUT/'audit_pairing.py',OUT/'PAIRING_AUDIT.json',
           OLD/'LOCK.json',OLD/'analysis/RESULTS.json',OLD/'FITS_DONE.json',OLD/'INDEPENDENT_AUDIT.json']
    for name in ['study_core.py','train_ae.py','build_raw_cache.py','run_jarvis_python.sh']:
        p=ROOT/'scripts'/name; assert sha256(p)==oldlock['hashes'][str(p.relative_to(ROOT))]
        paths.append(p)
    sampledir=OUT/'pilot_samples'; sampledir.mkdir(exist_ok=False)
    for fold in range(3):
        folder=ROOT/f'data/processed/fold_{fold}'
        for name in ['expression_log1p.npz','partitions.npz','manifest.json']:
            p=folder/name
            assert sha256(p)==oldlock['hashes'][str(p.relative_to(ROOT))],str(p)
            paths.append(p)
        parts=np.load(folder/'partitions.npz')
        forbidden=np.concatenate([parts[k] for k in ['probe','validation','test']])
        for seed in SEEDS:
            p=OLD/f'samples/f{fold}_s{seed}.npz'
            assert sha256(p)==oldlock['sample_hashes'][str(p.relative_to(ROOT))]
            s=np.load(p); low,high=s['low'],s['high']
            mapped=aligned_low(low,high)
            assert len(low)==len(high)==20000 and (mapped==high).sum()==19100
            assert not np.intersect1d(mapped,forbidden).size
            assert np.isin(mapped,parts['train']).all()
            dest=sampledir/f'f{fold}_s{seed}.npz'
            np.savez_compressed(dest,aligned_low=mapped,old_low=low,high=high)
            paths += [p,dest]
            for condition in ['low','high']:
                f=fits[fold,seed,condition]; run=ROOT/f['run']
                assert sha256(run/'selected.npz')==f['selected_sha256']
                config=load(run/'config.json')
                assert config['device']=='cpu' and config['width']==8 and config['epochs']==400
                assert config['batch']==512 and config['lr']==.001 and config['seed']==seed
                paths += [run/n for n in ['selected.npz','checkpoint_0000.npz','config.json','result.json']]
    lock=dict(utc=datetime.now(timezone.utc).isoformat(),seeds=SEEDS,folds=[0,1,2],
        new_fits=24,workers=4,threads_per_worker=1,device='cpu',reuse='old high and low; development only',
        gate=dict(max_variance_ratio=.5,max_each_leave_one_out_ratio_exclusive=1.),
        bootstrap=dict(count=10000,seed=20261116,percentiles=[2.5,97.5],minimum_valid=9900),
        hashes={str(p.relative_to(ROOT)):sha256(p) for p in paths})
    save_json(OUT/'PILOT_LOCK.json',lock)
    print(json.dumps({'prepared':24,'lock_sha256':sha256(OUT/'PILOT_LOCK.json')}),flush=True)


def initialize():
    global LIMIT
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and not torch.cuda.is_available()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    LIMIT=threadpool_limits(limits=1)


def worker(task):
    global CACHE
    fold,seed=task
    if CACHE.get('fold')!=fold:
        d=ROOT/f'data/processed/fold_{fold}'
        matrix=sparse.load_npz(d/'expression_log1p.npz'); parts=np.load(d/'partitions.npz')
        CACHE=dict(fold=fold,matrix=matrix,validation=matrix[parts['validation']].toarray())
    sample=OUT/f'pilot_samples/f{fold}_s{seed}.npz'
    rows=np.load(sample)['aligned_low']; run=OUT/f'pilot_fits/f{fold}_s{seed}_aligned_low'
    with (OUT/f'fit_log_f{fold}_s{seed}.txt').open('x') as log:
        from contextlib import redirect_stdout
        with redirect_stdout(log):
            result=fit_ae(CACHE['matrix'][rows].toarray(),CACHE['validation'],8,seed,True,run,
                device='cpu',metadata=dict(phase='cell-aligned development pilot',fold=fold,
                    sample_sha256=sha256(sample),pilot_lock_sha256=sha256(OUT/'PILOT_LOCK.json')))
    original=OLD/f'fits/f{fold}_s{seed}_d8_low_relu/checkpoint_0000.npz'
    new=np.load(run/'checkpoint_0000.npz'); old=np.load(original)
    for key in ['W','b']: np.testing.assert_array_equal(new[key],old[key])
    return dict(fold=fold,seed=seed,run=str(run.relative_to(ROOT)),**result)


def ratio(a,b):
    denominator=float(np.var(b,ddof=1))
    if denominator<=0 or not np.isfinite(denominator): return None
    r=float(np.var(a,ddof=1)/denominator)
    return r if np.isfinite(r) else None


def analyze():
    lock=load(OUT/'PILOT_LOCK.json'); verify(lock)
    fits=load(OUT/'PILOT_FITS_DONE.json')['fits']; assert len(fits)==24
    assert {(f['fold'],f['seed']) for f in fits}=={(f,s) for f in range(3) for s in SEEDS}
    original_fits={(r['fold'],r['seed'],r['condition']):r for r in load(OLD/'FITS_DONE.json')['fits']}
    old={(r['fold'],r['seed'],r['condition']):r for r in load(OLD/'analysis/RESULTS.json')['records']}
    records=[]
    for f in fits:
        fold,seed=f['fold'],f['seed']; run=ROOT/f['run']
        assert sha256(run/'selected.npz')==f['selected_sha256']
        panel=load(ROOT/f'data/processed/fold_{fold}/manifest.json')['panel_local']['cDC2']
        assert len(panel)==20
        values={}
        for condition in ['low','high','aligned_low']:
            path=run/'selected.npz' if condition=='aligned_low' else ROOT/old[fold,seed,condition]['run']/'selected.npz'
            D,_=dimensionality(np.load(path)['W'])
            values[condition]=float(D[panel].mean())
            if condition!='aligned_low':
                np.testing.assert_allclose(values[condition],old[fold,seed,condition]['geometry']['A'],rtol=1e-10,atol=1e-13)
        records.append(dict(fold=fold,seed=seed,**values))
    olddiff=[];newdiff=[]
    for seed in SEEDS:
        r=[x for x in records if x['seed']==seed]; assert len(r)==3
        olddiff.append(float(np.mean([x['low']-x['high'] for x in r])))
        newdiff.append(float(np.mean([x['aligned_low']-x['high'] for x in r])))
    B,C=np.array(olddiff),np.array(newdiff)
    r=ratio(C,B); loo=[ratio(np.delete(C,j),np.delete(B,j)) for j in range(8)]
    rng=np.random.default_rng(20261116); boot=[]; degenerate=0
    for _ in range(10000):
        idx=rng.integers(0,8,8); q=ratio(C[idx],B[idx])
        if q is None: degenerate+=1
        else: boot.append(q)
    gate=r is not None and all(v is not None for v in loo)
    passed=bool(gate and r<=.5 and all(v<1 for v in loo))
    result=dict(status='complete',scope='Exploratory efficiency screen; no H1 test',seeds=SEEDS,
        records=records,old_contrasts=B.tolist(),aligned_contrasts=C.tolist(),
        old_sd=float(B.std(ddof=1)),aligned_sd=float(C.std(ddof=1)),variance_ratio=r,
        leave_one_out_ratios=loo,gate_passed=passed,gate_evaluable=gate,
        descriptive_bootstrap_ratio_interval=np.percentile(boot,[2.5,97.5]).tolist() if len(boot)>=9900 else None,
        valid_bootstraps=len(boot),degenerate_bootstraps=degenerate,
        total_new_fit_cpu_seconds=sum(f['seconds'] for f in fits),
        baseline_low_fit_seconds=sum(original_fits[f,s,'low']['seconds'] for f in range(3) for s in SEEDS),
        baseline_high_fit_seconds=sum(original_fits[f,s,'high']['seconds'] for f in range(3) for s in SEEDS),
        lock_sha256=sha256(OUT/'PILOT_LOCK.json'),old_primary_sha256=sha256(OLD/'analysis/RESULTS.json'))
    result['estimated_two_fit_production_cost_ratio']=(result['total_new_fit_cpu_seconds']+result['baseline_high_fit_seconds'])/(result['baseline_low_fit_seconds']+result['baseline_high_fit_seconds'])
    result['timing_scope']='Historical and current wall times may differ with system load; this is approximate two-fit cost, not a one-fit production saving.'
    verify(lock)
    save_json(OUT/'PILOT_RESULTS.json',result)
    save_json(OUT/'PILOT_DONE.json',dict(status='complete',utc=datetime.now(timezone.utc).isoformat(),
        results_sha256=sha256(OUT/'PILOT_RESULTS.json'),lock_sha256=sha256(OUT/'PILOT_LOCK.json')))
    print(json.dumps({k:v for k,v in result.items() if k not in ['records','old_contrasts','aligned_contrasts']}),flush=True)


def train():
    assert Path.cwd().resolve()==ROOT
    initialize();lock=load(OUT/'PILOT_LOCK.json');verify(lock)
    assert lock['seeds']==SEEDS and not (OUT/'PILOT_FITS_DONE.json').exists()
    started=time.monotonic();fits=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=initialize) as pool:
        pending=[pool.submit(worker,(f,s)) for f in range(3) for s in SEEDS]
        for future in as_completed(pending):
            fit=future.result();fits.append(fit)
            progress=dict(completed=len(fits),planned=24,last_fold=fit['fold'],last_seed=fit['seed'],
                          elapsed_seconds=time.monotonic()-started)
            save_json(OUT/'PILOT_PROGRESS.json',progress); print(json.dumps(progress),flush=True)
    verify(lock)
    save_json(OUT/'PILOT_FITS_DONE.json',dict(status='complete',fits=fits,wall_seconds=time.monotonic()-started))
    analyze()


def launch():
    assert Path.cwd().resolve()==ROOT and ROOT.stat().st_uid==os.getuid()
    assert (OUT/'PILOT_LOCK.json').exists() and not (OUT/'PILOT_LAUNCH.json').exists()
    verify(load(OUT/'PILOT_LOCK.json'))
    os.umask(0o077)
    with (OUT/'pilot.log').open('x') as log:
        process=subprocess.Popen(['bash',str(ROOT/'scripts/run_jarvis_python.sh'),str(OUT/'run_pilot.py'),'train'],
            cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'),stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=process.pid,utc=datetime.now(timezone.utc).isoformat(),new_fits=24,workers=4,
                 threads_per_worker=1,device='cpu',lock_sha256=sha256(OUT/'PILOT_LOCK.json'))
    save_json(OUT/'PILOT_LAUNCH.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['prepare','train','launch'])
    args=parser.parse_args();{'prepare':prepare,'train':train,'launch':launch}[args.action]()
