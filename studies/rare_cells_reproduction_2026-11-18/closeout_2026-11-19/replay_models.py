"""Independent CPU replay of selected original models; no fitting or GPU use."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '4'
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse, linalg
from threadpoolctl import threadpool_limits

ROOT = Path('/work/rare-cell-study')
OUT = Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    start=time.monotonic(); records=[]; hashes={}; maxerr=0.
    for fold in range(3):
        p=ROOT/f'data/processed/fold_{fold}'
        inputs=[p/'expression_log1p.npz',p/'partitions.npz']
        hashes.update({str(q):sha(q) for q in inputs})
        x=sparse.load_npz(inputs[0]); parts=np.load(inputs[1])
        te=x[parts['test']].toarray().astype(np.float64)
        va=x[parts['validation']].toarray().astype(np.float64)
        keep=(te.var(0)>0)&(va.var(0)>0); del va,x
        a=te[:,keep]-te[:,keep].mean(0); n=len(a)
        cov=a.T@a/n; variance=np.diag(cov).copy()
        ev=linalg.eigvalsh(cov)[::-1]
        corr=cov/np.sqrt(variance[:,None]*variance[None,:])
        ec=linalg.eigvalsh(corr)[::-1]; del cov,corr,a
        rp=ROOT/f'claude_review_20261118/out/G_cdc2_fold{fold}.json'
        hashes[str(rp)]=sha(rp); review=json.loads(rp.read_text())
        for kind,d,condition in [('relu',8,'high'),('relu',8,'low'),('relu',128,'high'),('linear',8,'high')]:
            file=ROOT/f'results/main_fits_v1/f{fold}_s0_d{d}_{condition}_{kind}/selected.npz'
            hashes[str(file)]=sha(file)
            with np.load(file) as f:w=f['W'].astype(float);b=f['b'].astype(float)
            sse=np.zeros(int(keep.sum()))
            for i in range(0,len(te),2048):
                t=te[i:i+2048]; pred=(t@w.T)@w+b
                if kind=='relu':pred=np.maximum(pred,0)
                sse+=np.sum((t[:,keep]-pred[:,keep])**2,axis=0)
            explained=float(variance.sum()-sse.sum()/n)
            s=float(np.sum(1-sse/(n*variance)))
            r=next(r for r in review if (r['seed'],r['model'],r['width'],r['condition'])==(0,kind,d,condition))['own_decoder']
            actual={'explained_variance':explained,'variance_ceiling':float(ev[:d+1].sum()),
                    'variance_excess':explained-float(ev[:d+1].sum()),'S':s,'ceiling':float(ec[:d+1].sum())}
            errors={k:abs(v-r[k]) for k,v in actual.items()}
            assert max(errors.values())<1e-6,errors
            maxerr=max(maxerr,max(errors.values()))
            row={'fold':fold,'seed':0,'model':kind,'width':d,'condition':condition,**actual,
                 'tight_raw_cap_m':float(ev[:d].sum()),'tight_raw_excess':explained-float(ev[:d].sum()),
                 'tight_standardized_cap_m':float(ec[:d].sum()),'tight_standardized_excess':s-float(ec[:d].sum()),
                 'max_replay_error':max(errors.values())}
            if kind=='linear':assert row['tight_raw_excess']<1e-6
            records.append(row); print(json.dumps(row),flush=True)
        del te
    assert all(sha(Path(p))==h for p,h in hashes.items())
    result={'status':'passed','replayed_models':len(records),'max_absolute_discrepancy':maxerr,
            'seconds':time.monotonic()-start,'records':records,'unchanged_input_sha256':hashes,
            'script_sha256':sha(Path(__file__)),'scope':'Selected-model numerical replay, not revalidation of every fit or population inference'}
    (OUT/'MODEL_REPLAY.json').write_text(json.dumps(result,indent=2)+'\n')
    print('MODEL_REPLAY_PASSED',len(records),flush=True)

if __name__=='__main__':
    with threadpool_limits(4):main()
