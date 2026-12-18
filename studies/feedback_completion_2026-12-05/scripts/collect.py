"""Local collection after server-side validation; model/prediction bundles stay on Jarvis."""
import json
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
REMOTE='/work/rare-cell-study/feedback_completion_2026-12-05'
HOST='compute-host'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',HOST]
def status(state,**extra):
    p=HERE/'COLLECTION_STATUS.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps({'state':state,'utc':datetime.now(timezone.utc).isoformat(),**extra},indent=2)+'\n');tmp.replace(p)
while True:
    q=subprocess.run(SSH+[f'cat {REMOTE}/COMPLETION_STATUS.json'],capture_output=True,text=True)
    if q.returncode:
        status('waiting_for_connection',returncode=q.returncode);time.sleep(20);continue
    s=json.loads(q.stdout)
    if s['state'] in ['validation_failed','blocked_by_queue_failure']:
        status('stopped_for_remote_failure',remote=s);raise SystemExit(1)
    if s['state']=='complete':break
    status('waiting_for_remote_validation',remote=s);time.sleep(15)
status('collecting')
for name in ['results','logs','scripts','versions']:
    (HERE/name).mkdir(exist_ok=True)
    subprocess.run(['rsync','-a','--exclude=*.npz',f'{HOST}:{REMOTE}/{name}/',str(HERE/name)+'/'],check=True)
for name in ['controls','fits']:
    (HERE/name).mkdir(exist_ok=True)
    subprocess.run(['rsync','-a','--include=*/','--include=*.json','--exclude=*',f'{HOST}:{REMOTE}/{name}/',str(HERE/name)+'/'],check=True)
subprocess.run(['rsync','-a','--include=/*.json','--include=/*.txt','--include=/*.jsonl','--exclude=*',f'{HOST}:{REMOTE}/',str(HERE)+'/'],check=True)
status('building_report_tables')
subprocess.run([sys.executable,'-B',str(HERE.parent/'final_report_2026-12-05/build_followup.py')],check=True)
status('complete',model_and_prediction_bundles=f'{HOST}:{REMOTE}',report_tables_generated=True)
print('COLLECTION_COMPLETE',flush=True)
