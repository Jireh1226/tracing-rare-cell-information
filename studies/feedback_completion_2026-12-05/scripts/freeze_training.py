"""Freeze the protocol and training implementation before the matched fits."""
import json
from followup_common import HERE,ROOT,FW,sha,write_json,utc,log

assert not (HERE/'FREEZE.json').exists()
assert json.loads((HERE/'results/METHOD_TESTS.json').read_text())['status']=='passed'
paths=[HERE/'PROTOCOL.txt',*sorted((HERE/'scripts').glob('*.py')),HERE/'scripts/run.sh']
old=[FW/'scripts/fw.py',FW/'scripts/s2_fit.py',FW/'scripts/s3_common.py',
     ROOT/'claude_review_20261118/scripts/common.py',ROOT/'claude_review_20261118/scripts/d_readouts.py',
     ROOT/'robustness_extension_2026-11-19/scripts/s2_rarity_grid.py',ROOT/'robustness_extension_2026-11-19/scripts/s1_marker_input.py']
out={'utc':utc(),'phase':'training','followup_files':{str(p.relative_to(HERE)):sha(p) for p in paths},
     'existing_source_files':{str(p):sha(p) for p in old},'method_tests':sha(HERE/'results/METHOD_TESTS.json'),
     'known_results':'Existing tied/PCA outcomes known; no new untied fit or threshold count observed.'}
write_json(HERE/'FREEZE.json',out);log('training_frozen',manifest_sha256=sha(HERE/'FREEZE.json'))
print('FROZEN',out['utc'],len(paths),'new files',len(old),'existing files')

