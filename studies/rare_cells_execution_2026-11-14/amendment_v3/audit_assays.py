"""Independent direct-error and epigraph-optimizer audit of saved assays."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import digest,guard,now,save


def weights(d):
    counts=pd.Series(d).value_counts()
    a=np.array([1/counts[x] for x in d]);return a/a.sum()


def main(root):
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    donors=obs.donor_id.to_numpy();labels=obs.AuthorCellType.to_numpy()
    errors=[];optimizer_checks=[];counts={};max_difference=0.;max_condition=0.;hashes={}
    for fold in range(3):
        folder=root/f'data/processed/fold_{fold}';dest=root/f'amendment_v3/fold_{fold}'
        x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        test=np.load(folder/'partitions.npz')['test']
        for d in np.unique(donors[test]):
            n=int(((donors[test]==d)&(labels[test]=='cDC2')).sum());counts[d]=n;assert n>=5
        table=pd.read_csv(dest/'affine_capacity.csv')
        for filename in ['conditional.csv','affine_capacity.csv','audit.json','SUMMARY.json']:
            hashes[str((dest/filename).relative_to(root))]=digest(dest/filename)
        for audit in json.loads((dest/'audit.json').read_text()):
            seed,cond,model,epoch=[audit[k] for k in ['seed','condition','model','epoch']]
            checkpoint=root/audit['checkpoint'];assert digest(checkpoint)==audit['checkpoint_sha256']
            a=np.load(checkpoint);W,b=a['W'].astype(float),a['b'].astype(float)
            coeff=dest/'coefficients'/f'f{fold}_s{seed}_{cond}_{model}_e{epoch}.npz'
            assert digest(coeff)==audit['coefficient_sha256']
            c=np.load(coeff);rows=c['training_rows'];markers=c['markers']
            select=table[(table.seed==seed)&(table.condition==cond)&(table.model==model)&(table.epoch==epoch)]
            for source,rr,betas in [('training_fit',rows,c['train_minimax']),('evaluation_oracle',test,c['evaluation_oracle'])]:
                zz=x[rr]@W.T
                Z=np.column_stack([(zz-c['zmean'])/c['zscale'],np.ones(len(rr))])
                y=x[rr][:,markers].toarray();p=zz@W[:,markers]+b[markers]
                if model=='relu':p=np.maximum(p,0)
                target=labels[rr]=='cDC2'
                ws=[weights(donors[rr][m]) for m in [target,~target]]
                source_rows=select[select.source==source].reset_index(drop=True)
                assert len(source_rows)==len(markers)
                for j in range(len(markers)):
                    r=source_rows.iloc[j];beta=betas[j]
                    scales=[r.scale_target,r.scale_background]
                    es=[];quadratics=[]
                    for m,w,s in zip([target,~target],ws,scales):
                        mz=Z[m];yy=y[m,j]
                        ref=w@np.square(p[m,j]-yy)
                        es.append(float((w@np.square(mz@beta-yy)-ref)/s))
                        quadratics.append((mz.T@(w[:,None]*mz)/s,mz.T@(w*yy)/s,float((w@np.square(yy)-ref)/s)))
                    difference=max(abs(es[0]-r.excess_target),abs(es[1]-r.excess_background))
                    max_difference=max(max_difference,difference);max_condition=max(max_condition,r.condition_number)
                    if difference>1e-7:errors.append({'reason':'direct mismatch','fold':fold,'difference':difference})
                    # Preselected coverage, independent optimizer initialized at zero.
                    # Every marker of seed0, low/weighted, both epochs/architectures.
                    if seed==0 and cond in ['low','weighted']:
                        def f(q,beta):H,h,k=q;return beta@H@beta-2*h@beta+k
                        cons=[]
                        for q in quadratics:
                            cons.append({'type':'ineq','fun':lambda v,q=q:v[-1]-f(q,v[:-1]),
                                'jac':lambda v,q=q:np.r_[-2*q[0]@v[:-1]+2*q[1],1.]})
                        v0=np.r_[np.zeros(9),max(q[2] for q in quadratics)+1]
                        result=minimize(lambda v:v[-1],v0,jac=lambda v:np.r_[np.zeros(9),1.],
                            constraints=cons,method='SLSQP',options={'ftol':1e-11,'maxiter':300})
                        delta=float(result.fun-r.upper)
                        feasible=min(con['fun'](result.x) for con in cons)>=-1e-7
                        okay=bool(result.success and feasible and abs(delta)<1e-6)
                        optimizer_checks.append({'fold':fold,'seed':seed,'condition':cond,'model':model,
                            'epoch':epoch,'gene':r.gene,'source':source,'passed':okay,
                            'message':str(result.message),'difference':delta})
                        if not okay:errors.append(optimizer_checks[-1])
    save(HERE/'NUMERICAL_AUDIT.json',dict(utc=now(),status='passed' if not errors else 'failed',
        errors=errors,independent_optimizer_checks=optimizer_checks,max_direct_difference=max_difference,
        max_condition_number=max_condition,heldout_target_counts=counts,input_hashes=hashes,
        caveat='Numerical audit, not rigorous interval-arithmetic certification.'))
    print(json.dumps({'status':'passed' if not errors else 'failed','failures':len(errors),
        'independent_checks':len(optimizer_checks),'max_direct_difference':max_difference,'max_condition':max_condition}))
    assert not errors


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):main(guard(a.root))
