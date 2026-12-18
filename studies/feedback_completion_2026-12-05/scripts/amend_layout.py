"""Record and freeze the diagnosed layout correction, retaining both earlier manifests."""
import json
from followup_common import HERE,sha,write_json,log,utc

for name in ['FREEZE.json','EVALUATION_FREEZE.json']:
    path=HERE/name;old=json.loads(path.read_text())
    assert (HERE/'versions/before_layout_fix'/name).exists()
    field='followup_files' if name=='FREEZE.json' else 'files'
    old[field]={rel:sha(HERE/rel) for rel in old[field]}
    old[field]['AMENDMENTS.txt']=sha(HERE/'AMENDMENTS.txt')
    old['amendment_utc']=utc();old['amendment']='Preserve PCA memory layout; before any untied fit; see AMENDMENTS.txt.'
    if name=='FREEZE.json': old['method_tests']=sha(HERE/'results/METHOD_TESTS.json')
    write_json(path,old)
log('layout_correction_frozen',training_manifest_sha256=sha(HERE/'FREEZE.json'),evaluation_manifest_sha256=sha(HERE/'EVALUATION_FREEZE.json'))
print('LAYOUT_CORRECTION_FROZEN')
