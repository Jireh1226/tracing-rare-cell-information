"""Detached sequential controller restricted to the reviewed study follow-ups."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path('/work/rare-cell-study')
sys.path.insert(0,str(ROOT/'amendment_v2'))
from common import guard,save,now,digest


if __name__=='__main__':
    root=guard(ROOT);out=root/'mechanism_v4'
    if '--controller' in sys.argv:
        for stage in ['context','swaps']:
            cmd=['bash',str(root/'scripts/run_jarvis_python.sh'),str(out/'followup.py'),
                 '--root',str(root),stage]
            result=subprocess.run(cmd,cwd=root,env=os.environ.copy())
            if result.returncode:
                save(out/'FOLLOWUP_STATUS.json',dict(status='failed',stage=stage,
                     returncode=result.returncode,utc=now()))
                raise SystemExit(result.returncode)
        save(out/'FOLLOWUP_STATUS.json',dict(status='complete',utc=now()))
    else:
        if (out/'followup_job.json').exists():raise RuntimeError('Already launched')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1')
        with (out/'followup.log').open('xb') as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--controller'],
                cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        record=dict(pid=child.pid,utc=now(),spec_sha256=digest(out/'FOLLOWUP_SPEC.md'),
                    script_sha256=digest(out/'followup.py'))
        save(out/'followup_job.json',record);print(json.dumps(record))
