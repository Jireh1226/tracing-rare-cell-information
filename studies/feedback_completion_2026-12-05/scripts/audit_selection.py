"""Check reused classifier penalties and recorded validation losses without refitting."""
import json
from pathlib import Path
from followup_common import HERE,FW,sha,write_json,utc

checked=0;max_loss=0.;max_ap=0.;source_hashes={}
for p in sorted((HERE/'results/units').glob('*.json')):
    unit=json.loads(p.read_text())
    oldpath=next(Path(q) for q in unit['old_sources_unchanged'] if q.endswith('/eval/RESULTS.json'))
    assert sha(oldpath)==unit['old_sources_unchanged'][str(oldpath)]
    source_hashes[str(oldpath)]=sha(oldpath)
    old={(r['condition'],r['representation'],r['d']):r for r in json.loads(oldpath.read_text())}
    for r in unit['records']:
        if not r['selection']['reused_selected_C']:continue
        o=old[(r['condition'],r['representation'],r['d'])]['step2_evaluation']['target']['selection']
        assert r['selection']['C']==o['C']
        diff=abs(r['selection']['validation_loss']-o['validation_loss'])
        assert diff<1e-5
        max_loss=max(max_loss,diff);max_ap=max(max_ap,abs(r['AP_replay_difference']));checked+=1
for p in sorted((HERE/'results/references').glob('*.json')):
    r=json.loads(p.read_text())
    oldpath=FW/(f"stage3/reference/site{r['fold']+1}.json" if r['pop']=='cDC2' else f"stage2/reference/{r['pop']}_fold{r['fold']}.json")
    assert sha(oldpath)==r['old_reference_sha256'];source_hashes[str(oldpath)]=sha(oldpath)
    o=json.loads(oldpath.read_text());o=o if r['pop']=='cDC2' else o['all_genes']
    assert r['selection']['C']==o['selection']['C']
    diff=abs(r['selection']['validation_loss']-o['selection']['validation_loss'])
    assert diff<1e-5
    max_loss=max(max_loss,diff);max_ap=max(max_ap,abs(r['AP_replay_difference']));checked+=1
out={'status':'passed','utc':utc(),'reused_classifier_selections_checked':checked,
     'max_validation_loss_difference':max_loss,'max_AP_difference':max_ap,'original_source_hashes':source_hashes}
write_json(HERE/'results/SELECTION_AUDIT.json',out)
print(json.dumps({k:v for k,v in out.items() if k!='original_source_hashes'},indent=2))
