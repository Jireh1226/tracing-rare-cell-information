"""Exact fixed-model direction analysis; see PROTOCOL.md. No fitting."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'
import sys
import json
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path('/work/rare-cell-study')
HERE = ROOT / 'rare_cells_representation_mechanism_2026-11-20'
REVIEW = ROOT / 'claude_review_20261118'
DC = ROOT / 'reproduction_20261118/decoder_completion_2026-11-19'

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def corr(a, b):
    return float(np.corrcoef(a,b)[0,1]) if min(np.std(a),np.std(b)) > 1e-12 else None

def score(y,p):
    e=p-y
    return {'mse':float(np.mean(e*e)), 'correlation':corr(y,p),
            'prediction_mean':float(np.mean(p)), 'zero_fraction':float(np.mean(p==0))}

def decompose(x,w,mu,j):
    z=x@w.T; zm=mu@w.T; norm=np.linalg.norm(w[:,j])
    if norm==0: return z,z,z,np.zeros(len(x)),np.zeros(len(x))
    u=w[:,j]/norm
    own=(x[:,j]-mu[j])*norm
    full=(z-zm)@u; context=full-own
    return z,z-own[:,None]*u,z-full[:,None]*u,own,context

def fixtures():
    rng=np.random.default_rng(20261120)
    x=rng.uniform(0,1,(100,2)); mu=x.mean(0)
    w=np.eye(2); z,zo,zp,a,c=decompose(x,w,mu,0)
    np.testing.assert_allclose(c,0,atol=1e-12)
    np.testing.assert_allclose(zo,zp,atol=1e-12)
    np.testing.assert_allclose(zp[:,1],z[:,1])
    # Sparse triangular code: three one-at-a-time features, two dimensions.
    th=np.arange(3)*2*np.pi/3; w=np.array([np.cos(th),np.sin(th)])
    x=np.vstack([np.zeros((1,3)),np.eye(3)*.2,np.eye(3)*.7,np.eye(3)])
    z,zo,zp,a,c=decompose(x,w,np.zeros(3),0)
    np.testing.assert_allclose(np.maximum(z@w,0),x,atol=1e-12)
    assert np.max(np.abs(zo-zp))>.4
    assert np.mean(c*c)>0
    # Correlated pooling has perfect linear recovery and overlap too.
    v=rng.uniform(0,1,100); x=np.column_stack([v,v]); w=np.ones((1,2))/np.sqrt(2)
    z,zo,zp,a,c=decompose(x,w,x.mean(0),0)
    np.testing.assert_allclose(z@w,x,atol=1e-12)
    np.testing.assert_allclose(a,c,atol=1e-12)
    # Neglect leaves zero input path.
    w=np.array([[0.,1.]])
    z,zo,zp,a,c=decompose(x,w,x.mean(0),0)
    np.testing.assert_allclose(z,zo); np.testing.assert_allclose(z,zp)
    # A closed decoder gate can hide a readable isolated input.
    w=np.array([[2.,0.]])
    z=x@w.T
    np.testing.assert_allclose(z[:,0]/2,x[:,0])
    assert np.all(np.maximum(z@w-10,0)==0)
    # Orthogonal rotations preserve the interventions and decoder outputs.
    w=rng.normal(size=(3,5)); x=rng.normal(size=(60,5)); mu=x.mean(0)
    q,_=np.linalg.qr(rng.normal(size=(3,3)))
    l=decompose(x,w,mu,0); r=decompose(x,q@w,mu,0)
    for k in range(3): np.testing.assert_allclose(l[k]@w,r[k]@(q@w),atol=1e-12)
    return {'status':'passed', 'controls':['dedicated','sparse_triangular','correlated_pooling','neglect','closed_gate','rotation_invariance']}

def main():
    HERE.mkdir(exist_ok=True)
    dest=HERE/'output'; dest.mkdir(exist_ok=False)
    dump(dest/'CONTROLS.json',fixtures())
    sys.path.insert(0,str(REVIEW/'scripts'))
    from common import fold,meta,GDT,marker_index,DATA,RAR
    m=meta(); records=[]; checks=[]; hashes={}
    for f in range(4):
        ix,_,x,symbols=fold(f); mk=marker_index(symbols,GDT)
        train=x[ix['training']].astype(np.float64); xt=x[ix['test']].astype(np.float64)
        mu=np.asarray(train.mean(0)).ravel()
        sd=np.sqrt(np.maximum(np.asarray(train.multiply(train).mean(0)).ravel()-mu*mu,0))
        donors=m['donor'][ix['test']]; target=m['celltype.l2'][ix['test']]=='gdT'
        for model in ['pca','relu']:
            for cond in ['low','weighted']:
                name=model+'_'+cond
                src=REVIEW/'out'/(f'pca_large/fold{f}_{cond}.npz' if model=='pca' else f'models_large/fold{f}_relu_{cond}.npz')
                cod=DC/f'output/fold{f}/{name}_codes.npz'; ridge=DC/f'output/fold{f}/{name}_ridge.npy'
                pred=DC/f'output/fold{f}/{name}_predictions.npz'
                for p in [src,cod,ridge,pred,RAR/f'fold{f}/split.npz']:
                    hashes[str(p)]=sha(p)
                s=np.load(src); w=s['components'].astype(float) if model=='pca' else s['W'].astype(float)
                b=s['mean']-w.T@(w@s['mean']) if model=='pca' else s['b'].astype(float)
                z=np.asarray(xt@w.T); zm=mu@w.T
                co=np.load(cod); coef=np.load(ridge)
                q=(coef/co['zs'][:,None])*co['ys'][None,:]
                intercept=co['ym']-co['zm']@q
                expected=np.load(pred)['ridge']; actual=z@q+intercept
                err=float(np.max(np.abs(actual-expected)))
                assert err<1e-7,err
                checks.append({'fold':f,'model':model,'condition':cond,'ridge_replay_max_error':err})
                norms=np.linalg.norm(w,axis=0)
                for k,(j,gene) in enumerate(zip(mk,GDT)):
                    norm=float(norms[j]); assert norm>0
                    u=w[:,j]/norm; load=u@w
                    cos=np.divide(load,norms,out=np.zeros_like(load),where=norms>0)
                    strength=np.abs(load)*sd; strength[j]=0
                    partners=np.argsort(-strength,kind='stable')[:5]
                    y=xt[:,j].toarray().ravel(); ytr=train[:,j].toarray().ravel()
                    own=(y-mu[j])*norm; full=(z-zm)@u; context=full-own
                    zo=z-own[:,None]*u; zp=z-full[:,None]*u
                    # Independent direct matrix check of mean-replacement identity.
                    np.testing.assert_allclose(zo,z-(y-mu[j])[:,None]*w[:,j],atol=1e-10)
                    np.testing.assert_allclose((zp-zm)@u,0,atol=1e-10)
                    h=w[:,j]@w; d=norm**4/np.sum(h*h)
                    coeff=w.T@q[:,k]
                    row={'fold':f,'model':model,'condition':cond,'marker':gene,
                         'norm':norm,'dimensionality':float(d),
                         'max_abs_cosine_other':float(np.max(np.abs(np.delete(cos,j)))),
                         'ridge_alignment_cosine':float(u@q[:,k]/np.linalg.norm(q[:,k])),
                         'ridge_own_input_coefficient':float(coeff[j]),'partners':[], 'donors':[]}
                    for l in partners:
                        yltr=train[:,l].toarray().ravel(); yl=xt[:,l].toarray().ravel()
                        ori=z@w[:,l]+b[l]; abl=zp@w[:,l]+b[l]
                        if model=='relu': ori=np.maximum(ori,0); abl=np.maximum(abl,0)
                        row['partners'].append({'gene':str(symbols[l]),'cosine':float(cos[l]),
                            'input_correlation_training':corr(ytr,yltr),
                            'contribution_sd_training':float(strength[l]),
                            'target_original_mse':float(np.mean((ori[target]-yl[target])**2)),
                            'target_direction_removed_mse':float(np.mean((abl[target]-yl[target])**2))})
                    for donor in np.unique(donors[target]):
                        t=(donors==donor)&target; a=own[t]; c=context[t]
                        r={'donor':str(donor),'n':int(t.sum()),'own_variance':float(np.var(a)),
                           'context_variance':float(np.var(c)), 'own_context_covariance':float(np.mean((a-a.mean())*(c-c.mean()))),
                           'own_context_correlation':corr(a,c),'direction_variance':float(np.var(full[t])),
                           'ridge_own_prediction_covariance':float(np.mean((y[t]-y[t].mean())**2)*coeff[j]),
                           'ridge_total_prediction_covariance':float(np.mean((y[t]-y[t].mean())*(actual[t,k]-actual[t,k].mean()))),
                           'states':{}}
                        assert abs(r['direction_variance']-r['own_variance']-r['context_variance']-2*r['own_context_covariance'])<1e-8*max(1,r['direction_variance'])
                        for label,code in [('intact',z),('own_mean_replaced',zo),('direction_removed',zp)]:
                            raw=code[t]@w[:,j]+b[j]
                            out=np.maximum(raw,0) if model=='relu' else raw
                            r['states'][label]={'decoder':score(y[t],out),'ridge':score(y[t],code[t]@q[:,k]+intercept[k])}
                        r['preactivation_means']={'own':float(np.mean(y[t])*norm**2),
                            'other':float(np.mean(z[t]@w[:,j]-y[t]*norm**2)), 'bias':float(b[j])}
                        row['donors'].append(r)
                    records.append(row)
                print('DONE',f,name,flush=True)
        dump(dest/f'fold{f}.json',[r for r in records if r['fold']==f])
    assert all(sha(p)==h for p,h in hashes.items())
    dump(dest/'RESULTS.json',records)
    dump(dest/'AUDIT.json',{'status':'passed','replays':checks,'source_hashes':hashes,'controls':fixtures(),
                           'script_hash':sha(__file__),'protocol_hash':sha(HERE/'PROTOCOL.md')})
    print('COMPLETE',len(records),'marker profiles; no fitting',flush=True)

if __name__=='__main__':
    if '--test' in sys.argv: print(json.dumps(fixtures()))
    else: main()
