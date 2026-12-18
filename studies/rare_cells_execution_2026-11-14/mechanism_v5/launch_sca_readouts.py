"""Explicitly gated use of idle authorized GPU1 for the original SCA readouts."""
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path('/work/rare-cell-study');sys.path.insert(0,str(ROOT/'amendment_v2'))
from common import guard,save,digest,now


def run():
    guard(ROOT);folder=ROOT/'mechanism_v5'
    for script,args in [('sca_v2_readouts.py',['--timing']),('sca_v2_readouts.py',[]),('evaluate_sca_v2.py',[])]:
        if script=='sca_v2_readouts.py' and not args:
            gate=json.loads((folder/'sca_v2_readouts/TIMING_GATE.json').read_text())
            if not gate['passed']:
                save(folder/'SCA_READOUT_DONE.json',dict(status='omitted_by_compute_gate',utc=now()));return
        subprocess.run(['bash','scripts/run_jarvis_python.sh','mechanism_v5/'+script,'--root',str(ROOT)]+args,cwd=ROOT,check=True)
    save(folder/'SCA_READOUT_DONE.json',dict(status='complete',utc=now()))


if __name__=='__main__':
    if '--launch' in sys.argv:
        guard(ROOT);folder=ROOT/'mechanism_v5';assert not (folder/'SCA_READOUT_LAUNCH.json').exists()
        assert json.loads((folder/'NAMED_DONE.json').read_text())['status']=='complete'
        assert json.loads((folder/'sca_v2_fits/SUMMARY.json').read_text())['status']=='complete'
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader'],text=True)
        uuid=dict(line.strip().split(', ') for line in gpu.splitlines())['1']
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
        assert not any(line.split(',')[0].strip()==uuid for line in apps.splitlines()),'GPU1 not idle; no job stopped or shared'
        paths=[folder/n for n in ['SCA_V2_READOUT_SPEC.md','sca_v2_readouts.py','evaluate_sca_v2.py','launch_sca_readouts.py']]
        paths += [ROOT/'scripts/readouts.py',ROOT/'scripts/study_core.py',ROOT/'scripts/summarize_results.py',ROOT/'amendment_v2/common.py']
        hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
        with (folder/'sca_v2_readouts.log').open('xb') as log:
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='1'
            p=subprocess.Popen(['bash','scripts/run_jarvis_python.sh','mechanism_v5/launch_sca_readouts.py'],cwd=ROOT,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(folder/'SCA_READOUT_LAUNCH.json',dict(utc=now(),pid=p.pid,uid=os.getuid(),input_hashes=hashes,gpu1_uuid=uuid));print(p.pid)
    else:run()
