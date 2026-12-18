"""Finish added diagnostics once the zero-control evaluation is complete."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import digest,guard,now,save
HERE=Path(__file__).resolve().parent


def run(root):
    start=time.monotonic();status=HERE/'finish_status.json'
    while not (HERE/'zero_readouts/SUMMARY.json').exists():
        if time.monotonic()-start>10800:raise TimeoutError('No complete readout artifact after three hours')
        save(status,{'utc':now(),'stage':'waiting for zero readouts','seconds':time.monotonic()-start})
        time.sleep(15)
    stages=[('retention_checks.py',['--source','zero'],'retention_zero/SUMMARY.json'),
            ('integrate_results.py',[],'integrated/SUMMARY.json'),
            ('audit_followups.py',[],'FINAL_AUDIT.json')]
    for script,extra,artifact in stages:
        if (HERE/artifact).exists():continue
        save(status,{'utc':now(),'stage':script,'source_sha256':digest(HERE/script)})
        subprocess.run([sys.executable,str(HERE/script),'--root',str(root),*extra],cwd=root,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'),check=True)
    save(status,{'utc':now(),'stage':'numerical pipeline complete; scientific review and report remain'})


def launch(root):
    receipt=HERE/'finish_job.json'
    if receipt.exists():raise RuntimeError('Already launched')
    cmd=[sys.executable,str(HERE/'finish_pipeline.py'),'--root',str(root),'run']
    with (HERE/'finish.log').open('x') as log:
        p=subprocess.Popen(cmd,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(receipt,{'pid':p.pid,'utc':now(),'command':cmd,'source_sha256':digest(__file__)})
    print(json.dumps({'pid':p.pid,'stage':'finish pipeline queued'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('stage',choices=['run','launch']);a=p.parse_args();root=guard(a.root)
    {'run':run,'launch':launch}[a.stage](root)
