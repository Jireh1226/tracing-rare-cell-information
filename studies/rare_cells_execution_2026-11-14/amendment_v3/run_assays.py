"""Private-folder CPU controller; never touches unrelated processes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import digest,guard,now,save


def run(root):
    def one(fold):
        if (HERE/f'fold_{fold}/SUMMARY.json').exists():
            return {'fold':fold,'status':'already completed'}
        with (HERE/f'fold_{fold}.log').open('a') as log:
            r=subprocess.run([sys.executable,str(HERE/'assays.py'),'--root',str(root),'--fold',str(fold)],
                 cwd=root,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
        return {'fold':fold,'returncode':r.returncode}
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(one,range(3)))
    save(HERE/'RUN_STATUS.json',dict(utc=now(),folds=results,
        status='complete' if all((HERE/f'fold_{f}/SUMMARY.json').exists() for f in range(3)) else 'failed'))


def launch(root):
    receipt=HERE/'job.json'
    if receipt.exists():raise RuntimeError('Existing job receipt; inspect before any relaunch')
    sources={p.name:digest(p) for p in [HERE/'SPEC.md',HERE/'assays.py',HERE/'run_assays.py',HERE/'test_assays.py']}
    save(HERE/'PRE_RUN_MANIFEST.json',dict(utc=now(),sources=sources))
    with (HERE/'controller.log').open('a') as log:
        p=subprocess.Popen([sys.executable,str(__file__),'--root',str(root),'run'],
            cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
    save(receipt,dict(pid=p.pid,utc=now(),root=str(root),sources=sources))
    print(json.dumps({'pid':p.pid,'receipt':str(receipt)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('mode',choices=['launch','run']);a=p.parse_args()
    (launch if a.mode=='launch' else run)(guard(a.root))
