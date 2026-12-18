"""Run independent validation and summaries when both bounded queues finish."""
import json
import subprocess
import sys
import time
from followup_common import HERE,utc,write_json,log

while True:
    states={name:json.loads((HERE/f'{name}_STATUS.json').read_text())
            for name in ['TRAINING','EVALUATION'] if (HERE/f'{name}_STATUS.json').exists()}
    if any(s['state']=='failed' for s in states.values()):
        write_json(HERE/'COMPLETION_STATUS.json',{'state':'blocked_by_queue_failure','utc':utc(),'queues':states})
        raise SystemExit(1)
    if len(states)==2 and all(s['state']=='complete' for s in states.values()): break
    write_json(HERE/'COMPLETION_STATUS.json',{'state':'waiting_for_queues','utc':utc(),'queues':states})
    time.sleep(10)
for name in ['audit_predictions.py','summarize.py']:
    write_json(HERE/'COMPLETION_STATUS.json',{'state':'validating','script':name,'utc':utc()})
    p=subprocess.run([sys.executable,'-B',str(HERE/'scripts'/name)])
    if p.returncode:
        write_json(HERE/'COMPLETION_STATUS.json',{'state':'validation_failed','script':name,'utc':utc(),'returncode':p.returncode})
        raise SystemExit(p.returncode)
write_json(HERE/'COMPLETION_STATUS.json',{'state':'complete','utc':utc()})
log('followup_completed')
