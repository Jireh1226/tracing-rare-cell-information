"""Post-hoc diagnostic: choose readout family using saved validation risk only."""
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'output/hao/rarity_mechanism'
def load(p):return json.loads(p.read_text())
def main():
    selections=[];values={}
    for fold in range(4):
        base=OUT/f'fold{fold}';rows=load(base/'RESULTS.json')
        for seed in range(3):
            for cond in ['high','low','weighted']:
                unit=base/f'relu_{seed}_{cond}'
                for target in ['gdT','MAIT']:
                    losses={f:load(unit/f'selection_{target}_{f}.json')['validation_loss'] for f in ['logistic','MLP']}
                    family=min(losses,key=lambda f:(losses[f],f!='logistic'))
                    row=next(r for r in rows if r['unit']==unit.name and r['target']==target and r['family']==family)
                    selections.append({'fold':fold,'seed':seed,'condition':cond,'target':target,'family':family,'validation_losses':losses})
                    for donor,metrics in row['test'].items():values[seed,cond,target,donor]=metrics['AP']
    levels=[];contrasts=[];donors=[f'P{i}' for i in range(1,9)]
    rng=np.random.default_rng(18);draw=rng.integers(0,8,(5000,8))
    for target in ['gdT','MAIT']:
        vectors={}
        for cond in ['high','low','weighted']:
            a=np.array([np.mean([values[s,cond,target,d] for s in range(3)]) for d in donors]);vectors[cond]=a
            levels.append({'target':target,'condition':cond,'AP':float(a.mean()),'donors':a.tolist()})
        for a,b in [('low','high'),('weighted','low'),('weighted','high')]:
            delta=vectors[a]-vectors[b]
            contrasts.append({'target':target,'contrast':a+'-'+b,'AP_difference':float(delta.mean()),
                'ci95':np.quantile(delta[draw].mean(1),[.025,.975]).tolist()})
    result={'scope':'Post-hoc explanatory sensitivity after seeing the fixed-family results. No new fitting; family choice uses saved validation log loss only. Does not replace the prespecified family-wise comparisons.',
            'selections':selections,'levels':levels,'contrasts':contrasts}
    (OUT/'READOUT_SELECTION_SENSITIVITY.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'levels':levels,'contrasts':contrasts},indent=2))

if __name__=='__main__':main()
