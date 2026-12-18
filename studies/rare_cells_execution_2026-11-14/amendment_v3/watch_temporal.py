"""Superseded by watch_temporal_v2.py after numerical review.

The already-running v1 guard will decline postprocessing because this source
hash changed. Training is untouched. See POSTPROCESS_CORRECTIONS.md.
"""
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


def watch(root):
    folder=HERE/'temporal'
    # The launcher writes this receipt immediately after spawning the watcher.
    for _ in range(20):
        if (folder/'postprocess_job.json').exists():break
        time.sleep(.1)
    sources=json.loads((folder/'postprocess_job.json').read_text())['sources']
    while not (folder/'SUMMARY.json').exists():
        job=json.loads((folder/'job.json').read_text())
        proc=Path(f'/proc/{job["pid"]}/cmdline')
        if not proc.exists() or str(HERE/'extend_training.py') not in proc.read_bytes().replace(b'\0',b' ').decode():
            save(folder/'POSTPROCESS_STATUS.json',dict(utc=now(),status='training controller absent; inspect'))
            return
        time.sleep(30)
    result=json.loads((folder/'SUMMARY.json').read_text())
    if result['status']!='complete':
        save(folder/'POSTPROCESS_STATUS.json',dict(utc=now(),status='training failure; inspect',failures=result['failures']))
        return
    if any(digest(HERE/p)!=h for p,h in sources.items()):
        save(folder/'POSTPROCESS_STATUS.json',dict(utc=now(),status='analysis source changed; inspect'))
        return
    rc=subprocess.run([sys.executable,str(HERE/'temporal_analysis.py'),'--root',str(root)],cwd=root).returncode
    save(folder/'POSTPROCESS_STATUS.json',dict(utc=now(),status='analysis complete; scientific review required' if rc==0 else 'analysis failed',returncode=rc))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('mode',choices=['launch','watch']);a=p.parse_args();root=guard(a.root)
    if a.mode=='watch':watch(root)
    else:
        folder=HERE/'temporal';receipt=folder/'postprocess_job.json'
        if receipt.exists():raise RuntimeError('Preserve existing watcher receipt')
        with (folder/'postprocess.log').open('a') as log:
            child=subprocess.Popen([sys.executable,str(__file__),'--root',str(root),'watch'],cwd=root,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(receipt,dict(utc=now(),pid=child.pid,sources={p.name:digest(p) for p in
            [Path(__file__),HERE/'temporal_analysis.py',HERE/'TEMPORAL_SPEC.md']}))
        print(json.dumps({'postprocess_pid':child.pid}))
