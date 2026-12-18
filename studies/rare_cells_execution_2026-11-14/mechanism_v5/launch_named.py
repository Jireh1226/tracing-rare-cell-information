"""Authorized private GPU1 correlation intervention followed by CPU scoring."""
import json
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path('/work/rare-cell-study');sys.path.insert(0,str(ROOT/'amendment_v2'))
from common import guard,save,digest,now


def run():
    guard(ROOT)
    for script,args in [('named_correlation.py',['run']),('score_named_correlation.py',[])]:
        subprocess.run(['bash','scripts/run_jarvis_python.sh','mechanism_v5/'+script,'--root',str(ROOT)]+args,cwd=ROOT,check=True)
    save(ROOT/'mechanism_v5/NAMED_DONE.json',dict(status='complete',utc=now()))


if __name__=='__main__':
    if '--launch' in sys.argv:
        guard(ROOT);folder=ROOT/'mechanism_v5';assert not (folder/'NAMED_LAUNCH.json').exists()
        assert (folder/'SUPPORT_DONE.json').exists()
        a=json.loads((folder/'named_correlation/AUDIT.json').read_text());assert a['status']=='complete'
        assert all(digest(ROOT/p)==h for p,h in a['input_hashes'].items())
        paths=[folder/n for n in ['NAMED_CORRELATION_V2_SPEC.md','named_correlation.py','score_named_correlation.py','launch_named.py','channel_core.py','readout_geometry.py','summarize_readouts.py']]
        sys.path.insert(0,str(folder))
        import score_named_correlation as scorer
        paths += [Path(f.__code__.co_filename) for f in [scorer.basis,scorer.factorize,scorer.panels,scorer.interval,scorer.fit_within,scorer.metric,scorer.original_prediction]]
        paths += [ROOT/p for p in a['input_hashes']]+[ROOT/'scripts/study_core.py',ROOT/'amendment_v2/common.py']
        for r in a['records']:
            path=folder/f"named_correlation/f{r['fold']}_s{r['seed']}_assignments.npz";assert digest(path)==r['assignment_sha256'];paths.append(path)
            for m in [0,1]:
                old=folder/f"output_loss/f{r['fold']}_s{r['seed']}_m{m}_c0"
                paths += [old/n for n in ['checkpoint_0000.npz','checkpoint_0400.npz','RESULT.json','ORDER_HASHES.json']]
        hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
        with (folder/'named_correlation.log').open('xb') as log:
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='1'
            p=subprocess.Popen(['bash','scripts/run_jarvis_python.sh','mechanism_v5/launch_named.py'],cwd=ROOT,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(folder/'NAMED_LAUNCH.json',dict(utc=now(),pid=p.pid,uid=os.getuid(),input_hashes=hashes));print(p.pid)
    else:run()
