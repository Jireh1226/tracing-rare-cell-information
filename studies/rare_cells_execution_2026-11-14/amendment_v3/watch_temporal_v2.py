"""Reviewed artifact-driven postprocessing with dependency and input guards."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import guard,digest,now,save


def controller_matches(pid):
    try:
        raw=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    except (FileNotFoundError,ProcessLookupError):
        return False
    return str(HERE/'extend_training.py') in raw


def watch(root):
    folder=HERE/'temporal';receipt=folder/'postprocess_job_v2.json'
    for _ in range(20):
        if receipt.exists():break
        time.sleep(.1)
    manifest=json.loads(receipt.read_text())
    summary=folder/'SUMMARY.json'
    while not summary.exists():
        job=json.loads((folder/'job.json').read_text())
        if not controller_matches(job['pid']):
            # Successful completion may have occurred between the two checks.
            for _ in range(3):
                if summary.exists():break
                time.sleep(1)
            if not summary.exists():
                save(folder/'POSTPROCESS_STATUS_v2.json',dict(utc=now(),status='controller absent before summary; inspect'))
                return
            break
        time.sleep(30)
    result=json.loads(summary.read_text())
    if result['status']!='complete':
        save(folder/'POSTPROCESS_STATUS_v2.json',dict(utc=now(),status='training failure; inspect',failures=result['failures']))
        return
    changed=[p for p,h in manifest['hashes'].items() if digest(root/p)!=h]
    if changed:
        save(folder/'POSTPROCESS_STATUS_v2.json',dict(utc=now(),status='source/input changed; inspect',changed=changed))
        return
    stages=[('temporal_analysis_v2.py',[]),('donor_influence_v2.py',['--source','temporal']),
            ('expression_components.py',['--source','temporal'])]
    completed=[]
    for name,extra in stages:
        rc=subprocess.run([sys.executable,str(HERE/name),'--root',str(root),*extra],cwd=root).returncode
        if rc:
            save(folder/'POSTPROCESS_STATUS_v2.json',dict(utc=now(),status='analysis failed',stage=name,
                completed=completed,returncode=rc));return
        completed.append(name)
        save(folder/'POSTPROCESS_STATUS_v2.json',dict(utc=now(),status='analysis running',completed=completed))
    save(folder/'POSTPROCESS_STATUS_v2.json',dict(utc=now(),status='analysis complete; scientific review required',completed=completed))


def launch(root):
    folder=HERE/'temporal';receipt=folder/'postprocess_job_v2.json'
    if receipt.exists():raise RuntimeError('Preserve existing v2 watcher')
    paths=[HERE/n for n in ['watch_temporal_v2.py','temporal_analysis_v2.py','donor_influence_v2.py',
        'expression_components.py','assays.py','TEMPORAL_SPEC.md','DECOMPOSITION_ADDENDUM.md',
        'UNCERTAINTY_REVIEW.md','summary/conditional_seed_means.csv']]
    paths += [root/'amendment_v2'/n for n in ['common.py','decoder_controls.py',
        'analysis_original/geometry.csv','analysis_zero/geometry.csv']]
    paths.append(root/'data/raw/hca_observations.csv.gz')
    for f in range(3):
        data=root/f'data/processed/fold_{f}'
        paths += [data/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
        paths += [data/f'samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths}
    with (folder/'postprocess_v2.log').open('a') as log:
        child=subprocess.Popen([sys.executable,str(__file__),'--root',str(root),'watch'],cwd=root,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(receipt,dict(utc=now(),pid=child.pid,hashes=hashes,supersedes='postprocess_job.json',
        reason='Rank-aware geometry, complete contributions/provenance, and completion-race repair.'))
    print(json.dumps({'postprocess_v2_pid':child.pid,'guarded_files':len(hashes)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('mode',choices=['launch','watch']);a=p.parse_args();root=guard(a.root)
    (launch if a.mode=='launch' else watch)(root)
