"""Development-only feasible-point screen; no test outcomes used."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ.setdefault(k,'4')
from pathlib import Path
import json
import numpy as np
from scipy import sparse
import torch

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'output/hao'

@torch.no_grad()
def errors(xx,w,b):
    return np.concatenate([((torch.relu((v@w.T)@w+b)-v)**2).mean(1).cpu().numpy()
                           for v in xx.split(1024)])

def main():
    meta=np.load(DATA/'metadata.npz');x=sparse.load_npz(DATA/'log_tcells.npz')
    ci={c:i for i,c in enumerate(meta['cell_id'])};gi={g:i for i,g in enumerate(meta['gene_id'])}
    result=[]
    for fold in range(4):
        for seed in range(3):
            split=np.load(DATA/f'readouts_fold{fold}/split_seed{seed}.npz')
            train=np.array([ci[c] for c in split['representation_cells']])
            val=np.array([ci[c] for c in split['validation_cells']])
            genes=np.array([gi[g] for g in split['genes']])
            pc=np.load(DATA/f'pca_refined_fold{fold}/pca_seed{seed}.npz')
            a=torch.as_tensor(x[train][:,genes].toarray(),device='cuda')
            v=torch.as_tensor(x[val][:,genes].toarray(),device='cuda')
            vd=meta['donor'][val]
            for width in [20,50]:
                state=torch.load(DATA/f'ae_fold{fold}/ae_seed{seed}_width{width}.pt',map_location='cuda',weights_only=True)
                w=torch.as_tensor(pc['components'][:width],device='cuda')
                mu=torch.as_tensor(pc['mean'],device='cuda');b=mu-(mu@w.T)@w
                values={}
                for name,ww,bb in [('learned',state['W'],state['b']),('pca_relu',w,b)]:
                    te=errors(a,ww,bb);ve=errors(v,ww,bb)
                    values[name]={'training_mse':float(te.mean()),
                                  'validation_mse':float(np.mean([ve[vd==d].mean() for d in np.unique(vd)]))}
                improvements={k:1-values['pca_relu'][k]/values['learned'][k]
                              for k in ['training_mse','validation_mse']}
                row={'fold':fold,'seed':seed,'width':width,'values':values,
                     'relative_improvement':improvements,
                     'flag':bool(all(v>.001 for v in improvements.values()))}
                result.append(row);print(row,flush=True)
            del a,v
    report={'scope':'Fitting/validation only; threshold set in AE_INITIALIZATION_SCREEN.md',
            'flagged':sum(r['flag'] for r in result),'models':len(result),'rows':result}
    (DATA/'AE_INITIALIZATION_SCREEN.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;main()
