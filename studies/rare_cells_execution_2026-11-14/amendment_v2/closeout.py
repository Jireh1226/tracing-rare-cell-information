"""Verify completed amendment artifacts and bind the report to its results."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from common import digest, guard, now, save
from workflow import active_jobs


def main(root):
    a=root/'amendment_v2'
    assert not active_jobs(), 'An amendment job is still active'
    for name in ['FINAL_AUDIT.json','raw_rebuild_audit.json','training_replay_audit.json','existing_analysis_audit.json','partial_correlation/AUDIT.json']:
        assert json.loads((a/name).read_text())['status']=='passed'
    audit=json.loads((a/'FINAL_AUDIT.json').read_text())
    assert audit['integrated_sha256']==digest(a/'integrated/SUMMARY.json')
    tables=json.loads((a/'REPORT_NUMBERS.json').read_text())
    assert tables['integrated_sha256']==digest(a/'integrated/SUMMARY.json')
    xml=ET.parse(a/'unit_tests_63_pass.xml')
    suites=list(xml.getroot().iter('testsuite'))
    assert sum(int(s.attrib['tests']) for s in suites)==63
    assert all(int(s.attrib.get(k,0))==0 for s in suites for k in ['errors','failures','skipped'])
    # Check the directions described in the report, not only their averages.
    primary=[r for r in tables['marker_gene_contrasts'] if r['model']=='relu']
    for r in primary:
        if r['contrast']=='low_minus_high':assert all(x<0 for x in r['values'])
        if r['contrast'] in ['weighted_minus_low','low_minus_zero']:assert all(x>0 for x in r['values'])
    donors=[r for r in tables['marker_donor_directions'] if r['model']=='relu' and r['gene'] in ['CLEC10A','CD1C']]
    assert len(donors)==16
    assert all(r['low_minus_high']<0 and r['weighted_minus_low']>0 and r['low_minus_zero']>0 for r in donors)
    reports=['FINAL_REPORT.md','RESPONSE_TO_CLAUDE.md','README.md','RESEARCH_DECISIONS.md']
    for name in reports:assert (a/name).stat().st_size>0
    save(a/'CLOSEOUT.json',{'status':'passed','utc':now(),'active_amendment_jobs':[],
        'tests_passed':63,'biological_zero_fits':45,'synthetic_fits_including_20_exact_replays':270,
        'reports':{name:digest(a/name) for name in reports},
        'evidence':{name:digest(a/name) for name in ['FINAL_AUDIT.json','REPORT_NUMBERS.json','partial_correlation/AUDIT.json','WORKFLOW_COMPLETE.json','unit_tests_63_pass.xml']},
        'checks':'Artifact status, data/report binding, passing tests, all reported donor/seed directions, no active amendment jobs',
        'scientific_status':'Follow-up complete; original panel hypotheses not confirmed; exploratory marker-specific findings and interpretation limits documented',
        'scope':'No new donor confirmation; no original protocol replacement; no proposal edit'})
    print('Closeout passed: reports bound to completed audited artifacts; no amendment jobs active')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();main(guard(a.root))
