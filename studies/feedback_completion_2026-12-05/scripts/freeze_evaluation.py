"""Freeze additional evaluation code before reading any new operating-point counts."""
from followup_common import HERE,sha,write_json,utc,log,verify_frozen
verify_frozen()
assert not (HERE/'EVALUATION_FREEZE.json').exists()
paths=[HERE/'PROTOCOL.txt',HERE/'scripts/followup_common.py',HERE/'scripts/evaluate.py',HERE/'scripts/queue_eval.py',HERE/'scripts/freeze_evaluation.py']
write_json(HERE/'EVALUATION_FREEZE.json',{'utc':utc(),'files':{str(p.relative_to(HERE)):sha(p) for p in paths},
           'threshold_budgets':[.01,.001],'test_outcome_selection':'none; empirical thresholds use validation negatives only'})
log('evaluation_frozen',manifest_sha256=sha(HERE/'EVALUATION_FREEZE.json'))
print('EVALUATION_FROZEN')
