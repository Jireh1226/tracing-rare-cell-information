"""Resolve independent SLSQP termination warnings with a second optimizer."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize, NonlinearConstraint
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent;root=HERE.parent
sys.path.insert(0,str(root/'amendment_v2'))
from common import now,save
from audit_assays import weights


def run():
    audit=json.loads((HERE/'NUMERICAL_AUDIT.json').read_text())
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels=obs.AuthorCellType.to_numpy();donors=obs.donor_id.to_numpy();results=[]
    for failure in audit['errors']:
        f,s,c,m,e,source=[failure[k] for k in ['fold','seed','condition','model','epoch','source']]
        folder=root/f'data/processed/fold_{f}';out=HERE/f'fold_{f}'
        meta=[r for r in json.loads((out/'audit.json').read_text()) if
            (r['seed'],r['condition'],r['model'],r['epoch'])==(s,c,m,e)][0]
        cp=np.load(root/meta['checkpoint']);W,b=cp['W'].astype(float),cp['b'].astype(float)
        coef=np.load(out/'coefficients'/f'f{f}_s{s}_{c}_{m}_e{e}.npz')
        rr=coef['training_rows'] if source=='training_fit' else np.load(folder/'partitions.npz')['test']
        x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        genes=pd.read_csv(folder/'genes.csv',index_col=0)
        j=[str(genes.gene_symbols.iloc[k]) for k in coef['markers']].index(failure['gene'])
        y=x[rr][:,coef['markers'][j]].toarray().ravel();z=x[rr]@W.T
        p=z@W[:,coef['markers'][j]]+b[coef['markers'][j]]
        if m=='relu':p=np.maximum(p,0)
        Z=np.column_stack([(z-coef['zmean'])/coef['zscale'],np.ones(len(rr))])
        tab=pd.read_csv(out/'affine_capacity.csv')
        r=tab[(tab.seed==s)&(tab.condition==c)&(tab.model==m)&(tab.epoch==e)&
            (tab.source==source)&(tab.gene==failure['gene'])].iloc[0]
        target=labels[rr]=='cDC2';qs=[]
        for mask,scale in zip([target,~target],[r.scale_target,r.scale_background]):
            w=weights(donors[rr][mask]);a=Z[mask];yy=y[mask]
            ref=w@np.square(p[mask]-yy)
            qs.append((a.T@(w[:,None]*a)/scale,a.T@(w*yy)/scale,float((w@np.square(yy)-ref)/scale)))
        def fun(v):return np.array([v[-1]-(v[:-1]@H@v[:-1]-2*h@v[:-1]+k) for H,h,k in qs])
        def jac(v):return np.array([np.r_[-2*H@v[:-1]+2*h,1.] for H,h,k in qs])
        def hess(v,multipliers):
            a=np.zeros((10,10));a[:9,:9]=-2*sum(l*H for l,(H,h,k) in zip(multipliers,qs));return a
        initial=np.r_[np.zeros(9),max(q[2] for q in qs)+1]
        res=minimize(lambda v:v[-1],initial,jac=lambda v:np.r_[np.zeros(9),1.],
            hess=lambda v:np.zeros((10,10)),method='trust-constr',
            constraints=[NonlinearConstraint(fun,0,np.inf,jac=jac,hess=hess)],
            options={'gtol':1e-11,'xtol':1e-12,'barrier_tol':1e-12,'maxiter':2000})
        delta=float(res.fun-r.upper);feasible=float(fun(res.x).min())
        passed=bool(res.success and feasible>=-1e-7 and abs(delta)<1e-6)
        results.append(failure|dict(recheck_method='trust-constr',recheck_success=bool(res.success),
            recheck_message=str(res.message),recheck_difference=delta,minimum_slack=feasible,
            passed=passed))
    save(HERE/'OPTIMIZER_RECHECK.json',dict(utc=now(),status='passed' if all(r['passed'] for r in results) else 'failed',
        original_audit_preserved=True,rechecks=results))
    print(json.dumps(results,indent=2));assert all(r['passed'] for r in results)


if __name__=='__main__':
    with threadpool_limits(limits=2):run()
