"""Recompute selected intermediate outputs through z, independently of the logged dot-product calculation."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='2'
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path('/work/rare-cell-study')
HERE=ROOT/'rare_cells_training_dynamics_2026-11-20'
sys.path.insert(0,str(ROOT/'claude_review_20261118/scripts'))
from common import fold,meta,marker_index,GDT
m=meta();maxerr=0.;checks=0
for f in range(4):
    ix,_,x,symbols=fold(f);mk=marker_index(symbols,GDT)
    idx=ix['test'][m['celltype.l2'][ix['test']]=='gdT'];xx=x[idx].toarray().astype(float);don=m['donor'][idx]
    rows=json.loads((HERE/f'output/fold{f}/TRAJECTORY.json').read_text())
    for cond in ['low','weighted']:
        for ep in [1,20,100]:
            p=np.load(HERE/f'output/fold{f}/{cond}/epoch{ep:03}.npz')
            w,b=p['W'].astype(float),p['b'].astype(float)
            z=xx@w.T;pre=z@w[:,mk]+b[mk];pred=np.maximum(pre,0)
            for k,g in enumerate(GDT):
                row=next(r for r in rows if r['condition']==cond and r['epoch']==ep and r['gene']==g)
                for rec in row['groups']['test_target']:
                    t=don==rec['donor'];y=xx[t,mk[k]]
                    mse=float(np.mean((pred[t,k]-y)**2));err=abs(mse-rec['mse'])
                    maxerr=max(maxerr,err);assert err<1e-7
                    assert abs(float(np.mean(pred[t,k]==0))-rec['zero_fraction'])<1e-12
                    own=float(np.mean(y)*np.sum(w[:,mk[k]]**2))
                    other=float(np.mean(pre[t,k])-own-b[mk[k]])
                    assert abs(own-rec['own_mean'])<1e-7 and abs(other-rec['other_mean'])<1e-7
                    checks+=1
report={'status':'passed','checkpoint_count':24,'donor_marker_metric_groups_checked':checks,
        'maximum_mse_discrepancy':maxerr,'method':'dense x -> z -> decoder, compared with sparse direct-dot logs'}
(HERE/'INTERMEDIATE_AUDIT.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
