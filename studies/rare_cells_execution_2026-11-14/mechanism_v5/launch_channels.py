"""Run the reviewed channel assay after the factorial's ordinary scoring."""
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
    guard(ROOT);folder=ROOT/'mechanism_v5';start=time.monotonic()
    pid=json.loads((folder/'POST_GRID_LAUNCH.json').read_text())['pid']
    while not (folder/'POST_GRID_DONE.json').exists():
        proc=Path(f'/proc/{pid}')
        if not proc.exists() or proc.stat().st_uid!=os.getuid():raise RuntimeError('Scoring exited before completion')
        if b'mechanism_v5/post_grid.py' not in (proc/'cmdline').read_bytes():raise RuntimeError('Scoring PID changed')
        if time.monotonic()-start>14400:raise RuntimeError('Upstream wait exceeded scoped limit')
        time.sleep(10)
    for script in ['run_channels.py','summarize_channels.py']:
        print(json.dumps(dict(utc=now(),starting=script)),flush=True)
        subprocess.run(['bash','scripts/run_jarvis_python.sh','mechanism_v5/'+script,'--root',str(ROOT)],cwd=ROOT,check=True)
    save(folder/'CHANNEL_DONE.json',dict(utc=now(),status='complete',script_sha256=digest(__file__)))


if __name__=='__main__':
    if '--launch' in sys.argv:
        guard(ROOT);folder=ROOT/'mechanism_v5';assert not (folder/'CHANNEL_LAUNCH.json').exists()
        with (folder/'channels.log').open('xb') as log:
            p=subprocess.Popen(['bash','scripts/run_jarvis_python.sh','mechanism_v5/launch_channels.py'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(folder/'CHANNEL_LAUNCH.json',dict(utc=now(),pid=p.pid,uid=os.getuid()));print(p.pid)
    else:run()
