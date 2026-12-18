"""Read-only fitting-versus-held-out marker error at matched training steps."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ.setdefault(k,'4')
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import json
import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent;DATA=ROOT/'output/hao';OUT=DATA/'matched_steps';BASE=DATA/'rarity_mechanism'
def main():
    with np.load(DATA/'metadata.npz') as f:m={k:f[k] for k in f.files}
    ci={c:i for i,c in enumerate(m['cell_id'])};gi={g:i for i,g in enumerate(m['gene_id'])};x=sparse.load_npz(DATA/'log_tcells.npz')
    rows=[]
    for fold in range(4):
        split=np.load(BASE/f'fold{fold}/split.npz');genes=np.array([gi[g] for g in split['genes']])
        mi=np.array([np.flatnonzero(m['gene_symbol'][genes]==s)[0] for s in ['TRGV9','TRDV2','TRDC']])
        validation=np.array([ci[c] for c in split['validation_cells']]);validation=validation[m['celltype.l2'][validation]=='gdT']
        for seed in range(3):
            sample=np.load(BASE/f'fold{fold}/sample_{seed}_low.npz');fit=np.array([ci[c] for c in sample['cell_id']]);fit=fit[m['celltype.l2'][fit]=='gdT']
            assert len(fit)==50
            for cond in ['low','weighted']:
                unit=OUT/f'fold{fold}/{seed}_{cond}'
                for epoch in [100,400,800]:
                    state=torch.load(unit/f'epoch{epoch}.pt',map_location='cpu',weights_only=True);w=state['W'].numpy().astype(float);b=state['b'].numpy()[mi]
                    for group,idx in [('fitting',fit),('validation',validation)]:
                        a=x[idx][:,genes].astype(float);actual=a[:,mi].toarray();pred=np.maximum(np.asarray(a@w.T)@w[:,mi]+b,0)
                        donors=np.unique(m['donor'][idx])
                        for j,symbol in enumerate(['TRGV9','TRDV2','TRDC']):
                            per=(pred[:,j]-actual[:,j])**2
                            risk=float(np.mean([per[m['donor'][idx]==d].mean() for d in donors]))
                            rows.append({'fold':fold,'seed':seed,'condition':cond,'epoch':epoch,'group':group,'symbol':symbol,'donor_mean_mse':risk})
                    metrics=json.loads((unit/f'metrics{epoch}.json').read_text())
                    for symbol in ['TRGV9','TRDV2','TRDC']:
                        risk=np.mean([r['mse'] for r in metrics if r['symbol']==symbol and r['group']=='target'])
                        rows.append({'fold':fold,'seed':seed,'condition':cond,'epoch':epoch,'group':'test','symbol':symbol,'donor_mean_mse':float(risk)})
    levels=[]
    for epoch in [100,400,800]:
        for cond in ['low','weighted']:
            for group in ['fitting','validation','test']:
                v=[r['donor_mean_mse'] for r in rows if r['epoch']==epoch and r['condition']==cond and r['group']==group]
                levels.append({'epoch':epoch,'condition':cond,'group':group,'marker_mse':float(np.mean(v))})
    result={'scope':'Post-hoc read-only explanation of geometry/reconstruction disagreement. Same 50 fitting target cells for both conditions. Donors, markers, folds and seeds receive equal weight in this table; fitting donor counts are small.',
            'levels':levels,'rows':rows}
    (OUT/'GENERALIZATION_DIAGNOSTIC.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(levels,indent=2))

if __name__=='__main__':
    torch.set_num_threads(4)
    with threadpool_limits(4):main()
