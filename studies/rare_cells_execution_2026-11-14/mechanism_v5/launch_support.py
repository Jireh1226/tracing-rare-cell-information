"""Explicitly authorized support-factorial launch; no implicit upstream wait."""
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
    for args in [['support_mass.py','run'],['score_support.py']]:
        print(json.dumps(dict(utc=now(),starting=args)),flush=True)
        subprocess.run(['bash','scripts/run_jarvis_python.sh','mechanism_v5/'+args[0],
            '--root',str(ROOT)]+args[1:],cwd=ROOT,check=True)
    save(folder/'SUPPORT_DONE.json',dict(utc=now(),status='complete',script_sha256=digest(__file__)))


if __name__=='__main__':
    if '--launch' in sys.argv:
        guard(ROOT);folder=ROOT/'mechanism_v5';assert not (folder/'SUPPORT_LAUNCH.json').exists()
        assert json.loads((folder/'readout_budget/summary/SUMMARY.json').read_text())['status']=='complete'
        assert (folder/'SUPPORT_ACTIVATION.md').exists(),'Main-agent review of completed readout sensitivity required'
        paths=[folder/n for n in ['SUPPORT_MASS_SPEC.md','support_mass.py','score_support.py','SUPPORT_ACTIVATION.md','support_mass/POOL_AUDIT.json']]
        paths.append(Path(__file__))
        sys.path.insert(0,str(folder))
        import output_loss as fitter
        import readout_geometry as readout
        import score_support as scorer
        helpers=[fitter.fit,fitter.objective,fitter.seed_all,fitter.TiedAE.forward,fitter.save,fitter.guard,
            readout.affine_fit,readout.basis,readout.factorize,readout.outcome,readout.components,
            readout.donor_weights,scorer.score,scorer.panels,scorer.interval]
        paths += [Path(fn.__code__.co_filename) for fn in helpers]
        audit=json.loads((folder/'support_mass/POOL_AUDIT.json').read_text())
        assert all(digest(ROOT/p)==h for p,h in audit['input_hashes'].items())
        paths += [ROOT/p for p in audit['input_hashes']]
        for item in audit['runs']:
            path=folder/f"support_mass/f{item['fold']}_s{item['seed']}_rows.npz"
            assert digest(path)==item['rows_sha256'];paths.append(path)
        paths += [ROOT/'data/raw/hca_observations.csv.gz']
        for f in range(3):
            paths += [ROOT/f'data/processed/fold_{f}'/n for n in ['expression_log1p.npz','partitions.npz','manifest.json','genes.csv']]
            paths += [ROOT/f'data/processed/fold_{f}/samples_seed_{s}.npz' for s in range(5)]
        hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
        with (folder/'support_mass.log').open('xb') as log:
            env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']='1'
            p=subprocess.Popen(['bash','scripts/run_jarvis_python.sh','mechanism_v5/launch_support.py'],env=env,
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(folder/'SUPPORT_LAUNCH.json',dict(utc=now(),pid=p.pid,uid=os.getuid(),input_hashes=hashes));print(p.pid)
    else:run()
