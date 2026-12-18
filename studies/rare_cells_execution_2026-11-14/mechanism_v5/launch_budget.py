"""Private CPU assay, detached from SSH; never modifies old outputs."""
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path('/work/rare-cell-study')
sys.path.insert(0,str(ROOT/'amendment_v2'))
from common import guard,save,now,digest


def run():
    guard(ROOT);folder=ROOT/'mechanism_v5'
    for script in ['readout_budget.py','summarize_budget.py']:
        print(json.dumps(dict(utc=now(),starting=script)),flush=True)
        subprocess.run(['bash','scripts/run_jarvis_python.sh','mechanism_v5/'+script,'--root',str(ROOT)],cwd=ROOT,check=True)
    save(folder/'BUDGET_DONE.json',dict(utc=now(),status='complete',script_sha256=digest(__file__)))


if __name__=='__main__':
    if '--launch' in sys.argv:
        guard(ROOT);folder=ROOT/'mechanism_v5';assert not (folder/'BUDGET_LAUNCH.json').exists()
        with (folder/'readout_budget.log').open('xb') as log:
            p=subprocess.Popen(['bash','scripts/run_jarvis_python.sh','mechanism_v5/launch_budget.py'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(folder/'BUDGET_LAUNCH.json',dict(utc=now(),pid=p.pid,uid=os.getuid()));print(p.pid)
    else:run()
