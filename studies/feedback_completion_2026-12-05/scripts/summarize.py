"""Aggregate completed matched comparisons without selecting draws or changing rules."""
import csv
import json
from collections import defaultdict
import numpy as np
from followup_common import HERE,write_json,utc,log

def consistency(values,pop):
    a=np.asarray(values,float).reshape(4,3)
    positive=int((a>0).sum());nonpositive=int((a<=0).sum())
    folds=a.mean(1)
    pos=bool((folds>0).all() and (pop=='cDC2' or positive>=10))
    neg=bool((folds<=0).all() and (pop=='cDC2' or nonpositive>=10))
    return {'mean':float(a.mean()),'min':float(a.min()),'max':float(a.max()),
            'positive_units':positive,'nonpositive_units':nonpositive,'fold_means':folds.tolist(),
            'consistent_positive':pos,'consistent_nonpositive':neg,'values_by_fold_and_draw':a.tolist()}

def main():
    assert json.loads((HERE/'results/AUDIT.json').read_text())['status']=='passed'
    units=[json.loads(p.read_text()) for p in sorted((HERE/'results/units').glob('*.json'))]
    references=[json.loads(p.read_text()) for p in sorted((HERE/'results/references').glob('*.json'))]
    assert len(units)==36 and len(references)==12
    all_records=[r for u in units for r in u['records']]
    architecture={};table=[]
    for pop in ['Vd2','MAIT','cDC2']:
        rr=sorted([u for u in units if u['pop']==pop],key=lambda u:(u['fold'],u['draw']))
        normal,weighted=('N','W') if pop=='cDC2' else ('A','AW')
        tied=[];untied=[];levels=defaultdict(list);raw_changes=defaultdict(list);clipped=defaultdict(list)
        for u in rr:
            by={(r['condition'],r['representation'],r['d']):r for r in u['records']}
            for rep,values in [('relu',tied),('untied',untied)]:
                lo=by[(normal,rep,50)];hi=by[(weighted,rep,50)]
                values.append(hi['marker']['decoder_excess']-lo['marker']['decoder_excess'])
                clipped[rep].append(hi['marker']['decoder_marker_mse']-lo['marker']['decoder_marker_mse']
                                    -hi['marker']['ridge_clipped_marker_mse']+lo['marker']['ridge_clipped_marker_mse'])
                for metric in ['decoder_marker_mse','ridge_marker_mse']:
                    raw_changes[f'{rep}_{metric}'].append(hi['marker'][metric]-lo['marker'][metric])
                for name,r in [('uniform',lo),('weighted',hi)]:
                    for metric in ['decoder_marker_mse','ridge_marker_mse','decoder_excess']:
                        levels[f'{rep}_{name}_{metric}'].append(r['marker'][metric])
                    levels[f'{rep}_{name}_AP'].append(r['AP'])
            table.append({'pop':pop,'fold':u['fold'],'draw':u['draw'],'T_tied':tied[-1],'T_untied':untied[-1],'reduction_by_untying':tied[-1]-untied[-1]})
        architecture[pop]={'T_tied':consistency(tied,pop),'T_untied':consistency(untied,pop),
                           'B_tied_minus_untied':consistency(np.array(tied)-untied,pop),
                           'raw_marker_changes':{k:consistency(v,pop) for k,v in raw_changes.items()},
                           'clipped_ridge_sensitivity':{k:consistency(v,pop) for k,v in clipped.items()},
                           'decoder_excess_levels':{k:consistency(v,pop) for k,v in levels.items() if k.endswith('_decoder_excess')},
                           'mean_levels':{k:float(np.mean(v)) for k,v in levels.items()}}
    with (HERE/'results/architecture_by_unit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    pooled=[]
    for pop in ['Vd2','MAIT','cDC2']:
        refs=[r for r in references if r['pop']==pop]
        assert len(refs)==4
        keys=sorted({(r['condition'],r['representation'],r['d'],r['draw']) for r in all_records if r['pop']==pop})
        for budget in ['0.01','0.001']:
            refcounts={k:sum(r['thresholds'][budget]['test'][k] for r in refs) for k in ['TP','FN','FP','TN','positives','negatives']}
            row={'pop':pop,'condition':'all_genes','representation':'all_genes','d':refs[0]['d'],'draw':'shared','validation_FPR_budget':float(budget),**refcounts,
                 'additional_misses_vs_expression':0,'AP_donor_mean':float(np.mean([r['AP'] for r in refs]))}
            pooled.append(row)
            for condition,rep,d,draw in keys:
                rs=[r for r in all_records if (r['pop'],r['condition'],r['representation'],r['d'],r['draw'])==(pop,condition,rep,d,draw)]
                assert len(rs)==4 and len({r['fold'] for r in rs})==4
                counts={k:sum(r['thresholds'][budget]['test'][k] for r in rs) for k in ['TP','FN','FP','TN','positives','negatives']}
                assert counts['positives']==refcounts['positives'] and counts['negatives']==refcounts['negatives']
                pooled.append({'pop':pop,'condition':condition,'representation':rep,'d':d,'draw':draw,'validation_FPR_budget':float(budget),**counts,
                               'additional_misses_vs_expression':counts['FN']-refcounts['FN'],'AP_donor_mean':float(np.mean([r['AP'] for r in rs]))})
    for r in pooled:
        r['recall']=r['TP']/r['positives'];r['precision']=r['TP']/(r['TP']+r['FP']) if r['TP']+r['FP'] else None
        r['observed_test_FPR']=r['FP']/r['negatives']
    with (HERE/'results/threshold_counts_by_draw.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(pooled[0]));w.writeheader();w.writerows(pooled)
    per_group=[]
    reference_groups={(r['pop'],r['fold'],budget,g):v
                      for r in references for budget,q in r['thresholds'].items()
                      for g,v in q['test_by_group'].items()}
    for r in references+all_records:
        for budget,q in r['thresholds'].items():
            for group,v in q['test_by_group'].items():
                ref=reference_groups[(r['pop'],r['fold'],budget,group)]
                assert v['positives']==ref['positives'] and v['negatives']==ref['negatives']
                per_group.append({**{k:r[k] for k in ['pop','fold','draw','condition','representation','d']},
                                  'test_donor_or_batch':group,'validation_FPR_budget':float(budget),
                                  'selected_threshold':q['threshold'],**v,
                                  'additional_misses_vs_expression':v['FN']-ref['FN']})
    with (HERE/'results/threshold_counts_by_group.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(per_group[0]));w.writeheader();w.writerows(per_group)
    controls=[json.loads(p.read_text()) for p in sorted((HERE/'controls').glob('*/DONE.json'))]
    assert len(controls)==3
    fits=[f for u in sorted((HERE/'fits').glob('*/DONE.json')) for f in json.loads(u.read_text())['fits']]
    assert len(fits)==72
    output={'utc':utc(),'scope':'result-informed follow-up on original held-out splits','architecture':architecture,
            'threshold_rows':pooled,'units':36,'new_untied_fits':len(fits),'successful_untied_gpu_hours':sum(r['seconds'] for r in fits)/3600,
            'tied_replay_control_fits':sum(len(r['fits']) for r in controls),
            'successful_control_gpu_hours':sum(f['seconds'] for r in controls for f in r['fits'])/3600,
            'max_tied_replay_difference':max(max(f['original_checkpoint_max_difference'].values()) for r in controls for f in r['fits']),
            'warnings':[{'pop':r['pop'],'fold':r['fold'],'draw':r.get('draw'),'representation':r['representation'],'d':r['d'],'warnings':r['selection']['warnings']} for r in references+all_records if r['selection']['warnings']]}
    write_json(HERE/'results/SUMMARY.json',output);log('summary_completed',untied_fits=72,units=36)
    for pop,v in architecture.items():
        print(pop,'T tied',v['T_tied']['mean'],'T untied',v['T_untied']['mean'],'B',v['B_tied_minus_untied']['mean'],flush=True)
    print('POOLED_COUNT_ROWS',len(pooled),'READOUT_WARNINGS',len(output['warnings']))

if __name__=='__main__': main()
