"""Cross-artifact numerical audit; reads originals and writes only this receipt."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import digest,save,now,guard


def compare(a,b,keys,left,right,name,checks):
    assert not a.duplicated(keys).any(),name+' left duplicate'
    assert not b.duplicated(keys).any(),name+' right duplicate'
    z=a[keys+[left]].merge(b[keys+[right]],on=keys,how='outer',suffixes=('_left','_right'),indicator=True,validate='one_to_one')
    assert z['_merge'].eq('both').all(),(name,z['_merge'].value_counts().to_dict())
    l=left+'_left' if left==right else left;r=right+'_right' if left==right else right
    np.testing.assert_allclose(z[l],z[r],rtol=1e-8,atol=2e-9,equal_nan=True)
    checks[name]=dict(rows=len(z),max_absolute_error=float((z[l]-z[r]).abs().max()))


def run(root):
    dest=HERE/'FINAL_AUDIT_v2.json'
    if dest.exists():raise RuntimeError('Preserve completed audit')
    checks={};receipts=[HERE/f'fold_{f}/SUMMARY.json' for f in range(3)]
    receipts += [HERE/f'{s}/SUMMARY.json' for s in ['allocation','context','swaps','on_data','specificity','task_transfer_v2']]
    hashes={}
    output_paths=[HERE/f'fold_{f}/donor_gates.csv' for f in range(3)]
    output_paths += [root/f'amendment_v3/fold_{f}/conditional.csv' for f in range(3)]
    output_paths += [root/'amendment_v3/temporal/analysis_v2/conditional.csv']
    output_paths += [HERE/f'{s}/scores.csv' for s in ['context','swaps','on_data','specificity','task_transfer_v2']]
    output_paths += [HERE/'context/null_scores.csv',HERE/'on_data/canonical_correlations.csv']
    output_hashes={str(p.relative_to(root)):digest(p) for p in output_paths}
    for path in receipts:
        q=json.loads(path.read_text());assert q['status']=='complete',str(path)
        for p,h in q.get('input_hashes',{}).items():
            if p in hashes:assert h==hashes[p],p
            hashes[p]=h
    for p,h in hashes.items():assert digest(root/p)==h,p
    checks['unchanged_recorded_inputs']=len(hashes)
    gate=pd.concat([pd.read_csv(HERE/f'fold_{f}/donor_gates.csv') for f in range(3)],ignore_index=True)
    assert len(gate)==115200
    keys=['fold','seed','model','condition','epoch','donor','gene']
    factual=gate[(gate.population=='cDC2')&(gate.subset=='all')&
                 (((gate.model=='relu')&(gate['transform']=='relu'))|((gate.model=='linear')&(gate['transform']=='identity')))]
    previous=pd.concat([pd.read_csv(root/f'amendment_v3/fold_{f}/conditional.csv') for f in range(3)]+
                       [pd.read_csv(root/'amendment_v3/temporal/analysis_v2/conditional.csv')],ignore_index=True)
    previous=previous[previous.epoch.isin([400,1600])&(previous.subset=='all_target')]
    compare(factual,previous[previous.decoder=='original'],keys,'full_mse','mse','gate_vs_original_predictions',checks)
    swaps=pd.read_csv(HERE/'swaps/scores.csv');assert len(swaps)==14400
    sk=['fold','seed','epoch','population','subset','donor','gene']
    for cond,mask in [('low',0),('weighted',7)]:
        g=gate[(gate.model=='relu')&(gate.condition==cond)&(gate['transform']=='relu')]
        compare(swaps,g,sk,cond+'_mse','full_mse','swap_endpoint_'+cond,checks)
    np.testing.assert_allclose(swaps.direct_shapley+swaps.context_shapley+swaps.bias_shapley,swaps.total_gain,atol=1e-9,equal_nan=True)
    replay=pd.read_csv(HERE/'task_transfer_v2/scores.csv');assert len(replay)==38400
    assert (replay.reference_mse>0).all()
    assert set(replay.source)=={'factual','transferred'}
    for decoder in ['original','conditional_affine']:
        r=replay[(replay.source=='factual')&(replay.decoder==decoder)]
        t=replay[(replay.source=='transferred')&(replay.decoder==decoder)]
        compare(r,t,keys,'n','n','task_source_coverage_'+decoder,checks)
        compare(r,previous[previous.decoder==decoder],keys,'mse','mse','task_factual_'+decoder,checks)
        compare(r,previous[previous.decoder==decoder],keys,'reference_mse','mean_mse','task_reference_'+decoder,checks)
    context=pd.read_csv(HERE/'context/scores.csv');assert len(context)==38400
    mean=context[context.decoder=='mean']
    np.testing.assert_allclose(mean.mse,mean.reference_mse,atol=1e-12)
    null=pd.read_csv(HERE/'context/null_scores.csv');assert len(null)==32000
    assert null.moved_fraction.between(0,1).all() and null.mobile_fraction.between(0,1).all()
    assert (null.moved_fraction<=null.mobile_fraction+1e-12).all()
    checks['context_null_support']=dict(rows=len(null),min_moved=float(null.moved_fraction.min()),min_mobile=float(null.mobile_fraction.min()))
    on=pd.read_csv(HERE/'on_data/scores.csv');assert len(on)==3840
    cc=pd.read_csv(HERE/'on_data/canonical_correlations.csv');assert len(cc)==15360
    assert (cc.train_correlation.abs()<=1+1e-10).all() and (cc.heldout_correlation.abs()<=1+1e-10).all()
    checks['code_mapping_coverage']=dict(score_rows=len(on),canonical_rows=len(cc))
    checks['specificity_rows']=len(pd.read_csv(HERE/'specificity/scores.csv'))
    assert all(digest(root/p)==h for p,h in output_hashes.items())
    save(dest,dict(status='passed',utc=now(),checks=checks,script_sha256=digest(__file__),
         scored_file_hashes=output_hashes,
         receipt_hashes={str(p.relative_to(root)):digest(p) for p in receipts},
         scope='Cross-artifact and provenance audit, not independent biological replication.'))
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);run(guard(p.parse_args().root))
