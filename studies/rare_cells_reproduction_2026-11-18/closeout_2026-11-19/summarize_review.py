"""Recalculate review tables without modifying any input or fitting models."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
REVIEW=ROOT/'claude_review_2026-11-18/results'
manifest={}

def read(p):
    blob=p.read_bytes();manifest[str(p.relative_to(ROOT))]=hashlib.sha256(blob).hexdigest()
    return json.loads(blob)

def avg(x):return float(np.mean(x))

def main():
    replay=read(HERE/'MODEL_REPLAY.json')
    cap_adjustment={(r['fold'],r['width']):r['variance_ceiling']-r['tight_raw_cap_m']
                    for r in replay['records'] if r['model']=='relu' and r['condition']=='high'}
    g=sum([read(REVIEW/f'G_cdc2_fold{f}.json') for f in range(3)],[])
    results=[]
    for width in (8,128):
        for condition in ('high','low','weighted'):
            rows=[r for r in g if r['model']=='relu' and r['width']==width and r['condition']==condition]
            assert len(rows)==15
            results.append({'width':width,'condition':condition,'n':15,
              'raw_positive':sum(r['own_decoder']['variance_excess']>0 for r in rows),
              'tight_raw_positive':sum(r['own_decoder']['variance_excess']+cap_adjustment[(r['fold'],width)]>0 for r in rows),
              'standardized_own_positive':sum(r['own_decoder']['excess']>0 for r in rows),
              'folds':[{'fold':f,
                 'raw_own_excess':avg([r['own_decoder']['variance_excess'] for r in rows if r['fold']==f]),
                 'tight_raw_own_excess':avg([r['own_decoder']['variance_excess']+cap_adjustment[(f,width)] for r in rows if r['fold']==f]),
                 'standardized_own_excess':avg([r['own_decoder']['excess'] for r in rows if r['fold']==f]),
                 'standardized_trained_readout_excess':[r['readout_nl']['excess'] for r in rows if r['fold']==f and 'readout_nl' in r]}
                 for f in range(3)]})
    h=sum([read(REVIEW/f'H_hao_sparse_fold{f}.json') for f in range(4)],[])
    hao=[]
    for width in (8,50):
        for condition in ('high','low','weighted'):
            fvals=[]
            for f in range(4):
                rr=[r for r in h if r['width']==width and r['condition']==condition and r['fold']==f]
                p=next(r for r in rr if r['model']=='pca')
                a=[r for r in rr if r['model']=='relu'];assert len(a)==3
                fvals.append({'fold':f,'pca_AP':p['ap'],'relu_AP':avg([r['ap'] for r in a]),
                    'difference':avg([r['ap'] for r in a])-p['ap'],
                    'relu_own_raw_excess':avg([r['variance_excess'] for r in a])})
            hao.append({'width':width,'condition':condition,'folds':fvals,
                        'pca_AP':avg([r['pca_AP'] for r in fvals]),'relu_AP':avg([r['relu_AP'] for r in fvals])})
    rarity=[]; bytype=[]
    for f in range(3):
        r=read(REVIEW/f'G_cdc2_rare_fold{f}.json')
        ix=r['types'].index('cDC2')
        models={(q['seed'],q['width'],q['condition'],q['model']):q for q in r['models']}
        for d in (8,128):
            delta={}
            for model in ('relu','pca_clipped'):
                delta[model]=avg([models[(s,d,'low',model)]['explained_per_cell_by_type'][ix]
                                -models[(s,d,'high',model)]['explained_per_cell_by_type'][ix] for s in range(5)])
            rarity.append({'fold':f,'width':d,'low_minus_high':delta,'difference_of_changes':delta['relu']-delta['pca_clipped']})
            gain=np.mean([np.array(models[(s,d,'high','relu')]['explained_per_cell_by_type'])
                         -np.array(models[(s,d,'high','pca_clipped')]['explained_per_cell_by_type']) for s in range(5)],axis=0)
            freq=np.array(r['train_freq']); counts=np.array(r['test_counts'])
            for tag,mask in [('rare',freq<.01),('common',freq>=.05)]:
                bytype.append({'fold':f,'width':d,'group':tag,'cell_weighted_gain':float(np.average(gain[mask],weights=counts[mask])),
                              'number_of_types':int(mask.sum()),'interpretation':'descriptive; type identity and rarity are not randomized'})
    old=read(ROOT/'rare_cells_execution_2026-11-14/primary_resolution_2026-11-15/INDEPENDENT_AUDIT.json')
    out={'status':'passed','G':results,'H':hao,'cdc2_manipulated_rarity':rarity,'cross_type_association':bytype,
         'original_hypotheses':{k:old['endpoints'][k] for k in ('H1','H2')},
         'source_sha256':manifest,'notes':[
           'Table reconstruction from stored scores, not replay of trained readout weights.',
           'Full-feature standardized rule and additional raw-variance result are distinct.',
           'No maximum test-prefix selection used in this summary.',
           'Folds share training data; seed counts are not independent donor counts.']}
    (HERE/'REVIEW_TABLE_AUDIT.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'status':'passed','G_units':len(g),'H_units':len(h),'sources':len(manifest),
                     'H_width50_low':next(r for r in hao if r['width']==50 and r['condition']=='low'),
                     'cdc2_rarity':rarity},indent=2))

if __name__=='__main__':main()
