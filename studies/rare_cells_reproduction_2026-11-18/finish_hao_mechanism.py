"""Bounded completion chain for this project's remaining saved-model analyses."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'4')
from pathlib import Path
from datetime import datetime,timezone
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'output/hao';OUT=DATA/'cell_tracking'
deadline=time.monotonic()+12*3600
def wait_for(path):
    while not path.exists():
        if time.monotonic()>deadline:raise TimeoutError(str(path))
        time.sleep(20)
def run(script,*args):
    print('START',script,args,flush=True)
    subprocess.run([sys.executable,str(ROOT/script),*map(str,args)],cwd=ROOT,check=True)
    print('DONE',script,args,flush=True)
def main():
    receipt=OUT/'COMPLETION_STARTED.json'
    with receipt.open('x') as f:json.dump({'utc':datetime.now(timezone.utc).isoformat()},f)
    for fold in range(4):
        wait_for(DATA/'rarity_mechanism'/f'fold{fold}/RESULTS.json')
        wait_for(OUT/f'fold{fold}/RESULTS_natural.json')
        run('track_hao_cells.py','--stage','controlled','--folds',fold)
    # The first audit was already waiting in memory before extra scaler and
    # validation replay checks were added. Rerun the final version explicitly.
    wait_for(DATA/'rarity_mechanism/AUDIT.json')
    run('audit_hao_rarity.py')
    run('summarize_hao_rarity.py')
    run('audit_cell_tracking.py')
    run('summarize_cell_tracking.py')
    (OUT/'COMPLETION_DONE.json').write_text(json.dumps({'status':'complete','utc':datetime.now(timezone.utc).isoformat()},indent=2)+'\n')

if __name__=='__main__':
    try:main()
    except Exception as e:
        (OUT/'COMPLETION_ERROR.json').write_text(json.dumps({'error':repr(e)},indent=2)+'\n')
        raise
