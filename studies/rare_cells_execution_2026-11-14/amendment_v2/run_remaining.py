"""Artifact-dependent continuation, without hardcoded process IDs or job mutation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from common import digest, guard, now, save
HERE=Path(__file__).resolve().parent


def run(root):
    status=root/'amendment_v2/continuation_status.json'
    start=time.monotonic()
    while not (root/'amendment_v2/zero/SUMMARY.json').exists():
        if time.monotonic()-start>7200:raise TimeoutError('Zero-fit summary absent after two hours; inspect retained logs')
        save(status,{'utc':now(),'stage':'waiting for complete zero fit artifact','seconds':time.monotonic()-start})
        time.sleep(15)
    stages=[('zero_analysis','analyze_artifacts.py',['--source','zero'],'analysis_zero'),
            ('zero_decoder','decoder_controls.py',['--source','zero'],'decoder_zero'),
            ('zero_readouts','run_zero_readouts.py',[],'zero_readouts')]
    for name,script,extra,output in stages:
        if (root/f'amendment_v2/{output}/SUMMARY.json').exists():continue
        save(status,{'utc':now(),'stage':name,'script_sha256':digest(HERE/script)})
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='1' if name=='zero_readouts' else '-1')
        subprocess.run([sys.executable,str(HERE/script),'--root',str(root),*extra],cwd=root,env=env,check=True)
    save(status,{'utc':now(),'stage':'completed zero evaluation stages; integrated audit/report still required'})


def launch(root):
    receipt=root/'amendment_v2/continuation_job.json'
    if receipt.exists():raise RuntimeError('Already launched; retain receipt')
    cmd=[sys.executable,str(HERE/'run_remaining.py'),'--root',str(root),'run']
    with (root/'amendment_v2/continuation.log').open('x') as log:
        p=subprocess.Popen(cmd,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record={'pid':p.pid,'utc':now(),'command':cmd,'script_sha256':digest(__file__)}
    save(receipt,record);print(json.dumps(record))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('stage',choices=['run','launch']);a=p.parse_args();root=guard(a.root)
    {'run':run,'launch':launch}[a.stage](root)
