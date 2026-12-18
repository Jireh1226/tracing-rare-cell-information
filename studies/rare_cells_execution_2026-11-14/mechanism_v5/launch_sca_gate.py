"""Private CPU-only SCA numerical audit, with a persistent receipt."""
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path('/work/rare-cell-study')
sys.path.insert(0,str(ROOT/'amendment_v2'))
from common import guard,save,now,digest


if __name__=='__main__':
    guard(ROOT);folder=ROOT/'mechanism_v5'
    receipt=folder/'SCA_GATE_LAUNCH.json';assert not receipt.exists()
    assert not (folder/'sca_v2_audit').exists()
    subprocess.run(['bash','scripts/run_jarvis_python.sh','mechanism_v5/test_sca_v2.py'],cwd=ROOT,check=True)
    with (folder/'sca_v2_audit.log').open('xb') as log:
        p=subprocess.Popen(['bash','scripts/run_jarvis_python.sh','mechanism_v5/audit_sca_v2.py','--root',str(ROOT)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(receipt,dict(utc=now(),pid=p.pid,uid=os.getuid(),script_sha256=digest(__file__),
        scope='CPU-only training-pool numerical audit; no SCA representation/classifier fits'))
    print(p.pid)
