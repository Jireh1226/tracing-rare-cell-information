"""Single-command amendment workflow on the verified original study inputs.

Inputs: immutable raw cache, original fitted models and preparation artifacts.
This does not claim to rerun the entire original grid. Raw preprocessing and a
representative original fit are actually replayed as reproducibility checks.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from common import guard,now,save
HERE=Path(__file__).resolve().parent
STAGES=[
 ('rebuild_preprocessing.py',[],'raw_rebuild_audit.json',False),
 ('replay_fit.py',[],'training_replay_audit.json',False),
 ('analyze_artifacts.py',[],'analysis_original/SUMMARY.json',False),
 ('audit_existing_analysis.py',[],'existing_analysis_audit.json',False),
 ('run_zero.py',['fit'],'zero/SUMMARY.json',False),
 ('zero_pca_reference.py',[],'zero_pca/SUMMARY.json',False),
 ('run_synthetic.py',['run'],'synthetic/SUMMARY.json',False),
 ('partial_correlation.py',['run'],'partial_correlation/SUMMARY.json',False),
 ('audit_partial.py',[],'partial_correlation/AUDIT.json',False),
 ('analyze_artifacts.py',['--source','zero'],'analysis_zero/SUMMARY.json',False),
 ('decoder_controls.py',[],'decoder_original/SUMMARY.json',False),
 ('decoder_controls.py',['--source','zero'],'decoder_zero/SUMMARY.json',False),
 ('retention_checks.py',[],'retention_original/SUMMARY.json',False),
 ('retention_checks.py',['--source','zero'],'retention_zero/SUMMARY.json',False),
 ('linear_frontier.py',[],'linear_frontier/SUMMARY.json',False),
 ('run_zero_readouts.py',[],'zero_readouts/SUMMARY.json',True),
 ('integrate_results.py',[],'integrated/SUMMARY.json',False),
 ('report_numbers.py',[],'REPORT_NUMBERS.json',False),
 ('audit_followups.py',[],'FINAL_AUDIT.json',False)]


def active_jobs():
    active=[]
    for p in [HERE/'zero/job.json',HERE/'synthetic/job.json',HERE/'partial_correlation/job.json',HERE/'continuation_job.json',HERE/'finish_job.json']:
        if not p.exists():continue
        receipt=json.loads(p.read_text());pid=receipt['pid']
        proc=Path(f'/proc/{pid}/cmdline')
        if proc.exists():
            command=proc.read_bytes().replace(b'\0',b' ').decode(errors='replace')
            if str(HERE) in command:active.append({'pid':pid,'command':command})
    return active


def main(root,mode):
    pending=[{'script':s,'complete':(HERE/o).exists(),'artifact':o} for s,extra,o,gpu in STAGES]
    if mode=='plan':print(json.dumps(pending,indent=2));return
    if active_jobs():raise RuntimeError('Existing artifact-driven jobs are active; do not start a competing workflow')
    for script,extra,artifact,gpu in STAGES:
        if (HERE/artifact).exists():continue
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='1' if gpu else '-1')
        subprocess.run([sys.executable,str(HERE/script),'--root',str(root),*extra],cwd=root,env=env,check=True)
    # Re-run the numerical audit even on a completed workflow.
    subprocess.run([sys.executable,str(HERE/'audit_followups.py'),'--root',str(root)],cwd=root,check=True)
    save(HERE/'WORKFLOW_COMPLETE.json',{'utc':now(),'status':'completed and numerically audited',
        'inputs':'verified raw cache plus original model/preparation artifacts',
        'scope':'amendment workflow; original 135-fit grid not refitted in full'})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('mode',choices=['plan','run']);a=p.parse_args();main(guard(a.root),a.mode)
