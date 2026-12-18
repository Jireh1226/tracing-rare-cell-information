"""Launch only this study's sequential, two-thread CPU audit, detached from SSH."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path('/work/rare-cell-study')
sys.path.insert(0,str(ROOT/'amendment_v2'))
from common import guard,save,now,digest


def controller():
    root=guard(ROOT)
    for fold in range(3):
        command=['bash',str(root/'scripts/run_jarvis_python.sh'),
                 str(root/'mechanism_v4/gate_audit.py'),'--root',str(root),'--fold',str(fold)]
        result=subprocess.run(command,cwd=root,env=os.environ.copy())
        if result.returncode:
            save(root/'mechanism_v4/RUN_STATUS.json',dict(status='failed',fold=fold,
                 returncode=result.returncode,utc=now()))
            raise SystemExit(result.returncode)
    save(root/'mechanism_v4/RUN_STATUS.json',dict(status='complete',utc=now()))


if __name__=='__main__':
    root=guard(ROOT)
    if '--controller' in sys.argv:
        controller()
    else:
        out=root/'mechanism_v4'
        if (out/'job.json').exists(): raise RuntimeError('Audit already launched')
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='-1'
        with (out/'controller.log').open('xb') as log:
            child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--controller'],
                cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=True)
        record=dict(pid=child.pid,utc=now(),scope=str(out),spec_sha256=digest(out/'SPEC.md'),
                    script_sha256=digest(out/'gate_audit.py'))
        save(out/'job.json',record)
        print(json.dumps(record))
