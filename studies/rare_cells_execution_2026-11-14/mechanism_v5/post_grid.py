"""Continue scoped scoring once the reviewed grid completes successfully."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/work/rare-cell-study')
sys.path.insert(0,str(ROOT/'amendment_v2'))
from common import guard,save,now,digest


def run():
    guard(ROOT);folder=ROOT/'mechanism_v5'
    pid=json.loads((folder/'OUTPUT_LAUNCH.json').read_text())['pid']
    start=time.monotonic()
    while not (folder/'output_loss/SUMMARY.json').exists():
        proc=Path(f'/proc/{pid}')
        if not proc.exists() or proc.stat().st_uid!=os.getuid():raise RuntimeError('Training disappeared before completion')
        command=(proc/'cmdline').read_bytes()
        if b'mechanism_v5/output_loss.py' not in command:raise RuntimeError('Training PID no longer matches')
        if time.monotonic()-start>10800:raise RuntimeError('Training wait exceeded scoped limit')
        time.sleep(10)
    commands=[['mechanism_v5/score_output_loss.py','--root',str(ROOT)],
              ['mechanism_v5/summarize_output.py','--root',str(ROOT)]]
    for args in commands:
        print(json.dumps(dict(utc=now(),starting=args)),flush=True)
        subprocess.run(['bash','scripts/run_jarvis_python.sh']+args,cwd=ROOT,check=True)
    save(folder/'POST_GRID_DONE.json',dict(utc=now(),status='complete',script_sha256=digest(__file__)))


if __name__=='__main__':
    if '--launch' in sys.argv:
        guard(ROOT);folder=ROOT/'mechanism_v5';receipt=folder/'POST_GRID_LAUNCH.json'
        assert not receipt.exists()
        with (folder/'post_grid.log').open('xb') as log:
            p=subprocess.Popen(['bash','scripts/run_jarvis_python.sh','mechanism_v5/post_grid.py'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(receipt,dict(utc=now(),pid=p.pid,uid=os.getuid()));print(p.pid)
    else:run()
