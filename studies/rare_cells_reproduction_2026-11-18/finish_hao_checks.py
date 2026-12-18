"""Bounded dependency runner for this project's already specified fits/audits."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'
DEADLINE=time.monotonic()+7200

def wait_for(paths):
    while not all(p.exists() for p in paths):
        if time.monotonic()>DEADLINE:
            raise TimeoutError('Required producer outputs not complete within two hours')
        time.sleep(10)

def full(fold,gpu):
    destination=DATA/f'full_labels_fold{fold}/RESULTS.json'
    if destination.exists():return
    wait_for([DATA/f'ae_fold{fold}/ae_seed0_width50.pt',
              DATA/f'pca_refined_fold{fold}/pca_seed0.npz'])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
    with (DATA/f'full_labels_fold{fold}.log').open('w') as log:
        subprocess.run([sys.executable,'-u',str(ROOT/'run_hao_full_labels.py'),'--folds',str(fold)],
                       cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert destination.exists()
    print('FULL_LABEL_COMPLETE',fold,flush=True)

def audit(name):
    env=dict(os.environ,OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4',CUDA_VISIBLE_DEVICES='')
    with (DATA/f'{name}.log').open('w') as log:
        subprocess.run([sys.executable,'-u',str(ROOT/f'{name}.py')],cwd=ROOT,env=env,
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    print('AUDIT_COMPLETE',name,flush=True)

if __name__=='__main__':
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(full,2,0),pool.submit(full,3,1)]
            wait_for([DATA/f'pca_refined_fold{i}/RESULTS.json' for i in range(4)])
            audit('audit_hao_refined')
            wait_for([DATA/f'ae_fold{i}/RESULTS.json' for i in range(4)])
            audit('audit_hao_ae')
            for f in futures:f.result()
            wait_for([DATA/f'full_labels_fold{i}/RESULTS.json' for i in range(4)])
            audit('audit_hao_full_labels')
        (DATA/'CHECKS_COMPLETE.json').write_text(json.dumps({'status':'complete','time_utc':time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime())},indent=2)+'\n')
        print('CHECKS_COMPLETE',flush=True)
    except Exception as e:
        (DATA/'CHECKS_ERROR.json').write_text(json.dumps({'error':repr(e)},indent=2)+'\n')
        raise
