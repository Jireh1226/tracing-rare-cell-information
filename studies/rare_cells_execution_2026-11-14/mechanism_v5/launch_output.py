"""Launch only this study's reviewed output-objective grid."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/work/rare-cell-study')
sys.path.insert(0, str(ROOT/'amendment_v2'))
from common import guard, save, now

guard(ROOT)
assert Path(__file__).resolve().parent == ROOT/'mechanism_v5'
receipt = ROOT/'mechanism_v5/OUTPUT_LAUNCH.json'
assert not receipt.exists(), 'Preserve existing launch receipt'
assert not (ROOT/'mechanism_v5/output_loss/START.json').exists()
env = os.environ.copy()
env['CUDA_VISIBLE_DEVICES'] = '1'
command = ['bash', 'scripts/run_jarvis_python.sh', 'mechanism_v5/output_loss.py', '--root', str(ROOT)]
with (ROOT/'mechanism_v5/output_loss.log').open('xb') as log:
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
record = dict(utc=now(), pid=process.pid, command=command, root=str(ROOT),
              uid=os.getuid(), visible_devices='1')
save(receipt, record)
print(json.dumps(record))
