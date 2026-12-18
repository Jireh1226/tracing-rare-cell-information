"""Complete only numerically eligible, timing-approved SCA representations."""
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path('/work/rare-cell-study')
sys.path.insert(0,str(ROOT/'amendment_v2'))
from common import guard,save,now,digest


if __name__=='__main__':
    guard(ROOT);folder=ROOT/'mechanism_v5';receipt=folder/'SCA_FITS_LAUNCH.json'
    assert not receipt.exists()
    assert json.loads((folder/'sca_v2_fits/TIMING_GATE.json').read_text())['passed']
    assert json.loads((folder/'sca_v2_audit/SUMMARY.json').read_text())['status']=='passed'
    with (folder/'sca_v2_fits.log').open('xb') as log:
        p=subprocess.Popen(['bash','scripts/run_jarvis_python.sh','mechanism_v5/run_sca_v2_fits.py','--root',str(ROOT)],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save(receipt,dict(utc=now(),pid=p.pid,uid=os.getuid(),script_sha256=digest(__file__),
        scope='CPU-only SCA representations; classifier and test outcomes remain excluded'))
    print(p.pid)
