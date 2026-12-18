"""Exploratory fixed-score and refitted-probe interventions in saved 50D Hao encoders.
From the project root on Jarvis, run bash scripts/run_jarvis_python.sh representation_check_2026-12-12/probe_directions.py.
Only aggregated measures leave the experiment folder. No classifier or encoder is selected on test data.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import hashlib, json, warnings
import numpy as np
import torch
from scipy import sparse
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("error",category=ConvergenceWarning)
out=Path(__file__).resolve().parent
base=Path('reproduction_20261118/output/hao')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files={}
def load(p):
    files[str(p)]=sha(p)
    return np.load(p)
meta=load(base/'metadata.npz')
ci={s:i for i,s in enumerate(meta['cell_id'])}
gi={s:i for i,s in enumerate(meta['gene_id'])}
path=base/'log_tcells.npz'
files[str(path)]=sha(path)
x=sparse.load_npz(path)
labels=meta['celltype.l2']
donors=meta['donor']
rows=[]
seen=set()
for fold in range(4):
    folder=base/'rarity_mechanism'/f'fold{fold}'
    split=load(folder/'split.npz')
    ids=load(base/'cell_tracking'/f'fold{fold}/identities.npz')
    np.testing.assert_array_equal(split['genes'],ids['gene_id'])
    train,val,test=[np.array([ci[v] for v in split[k+'_cells']]) for k in ('training','validation','test')]
    assert not set(donors[test]) & (seen|set(donors[train])|set(donors[val]))
    assert not set(donors[train])&set(donors[val])
    seen.update(donors[test])
    ix=np.r_[test,train]
    n=len(test)
    y=(labels[ix]=='gdT').astype(int)
    masks={d:donors[test]==d for d in np.unique(donors[test])}
    genes=np.array([gi[v] for v in split['genes']])
    xx=x[ix][:,genes].astype(float)
    mark,ctrl=ids['gdT_markers'],ids['gdT_matched']
    assert set(meta['gene_symbol'][genes][mark])=={'TRDC','TRDV2','TRGV9'}
    assert not set(mark)&set(ctrl)
    for seed in range(3):
        for arm in ('high','low','weighted'):
            unit=folder/f'relu_{seed}_{arm}'
            p=unit/'selected.pt'
            files[str(p)]=sha(p)
            w=torch.load(p,map_location='cpu',weights_only=True)['W'].numpy().astype(float)
            assert w.shape==(50,len(genes))
            pred=load(unit/'predictions_gdT_logistic.npz')
            model=load(unit/'model_gdT_logistic.npz')
            sc=load(unit/'scale.npz')
            for field,values in [('y',y[:n]),('cell_id',split['test_cells']),('donor',donors[test])]:
                np.testing.assert_array_equal(pred[field],values)
            z=xx@w.T
            v=np.zeros(50)
            v[sc['variable']]=model['coef'].ravel()/sc['scale']
            b=model['intercept'].item()-sc['mean']@v[sc['variable']]
            p0=expit(z[:n]@v+b)
            err=np.max(abs(pred['p'].ravel()-p0))
            assert err<0.0001,err
            other=np.delete(w,mark,axis=1)
            gram=other@other.T
            ratio=float(np.sqrt(np.linalg.eigvalsh(gram)[0]/np.linalg.eigvalsh(gram)[-1]))
            assert ratio>1e-6
            norm=np.linalg.norm(other,axis=0)
            cos=(w[:,mark].T@other)/np.maximum(1e-30,norm[None,:]*np.linalg.norm(w[:,mark],axis=0)[:,None])
            scores={}
            def score(name,s):
                scores[name]={d:float(ap(y[:n][m],s[m])) for d,m in masks.items()}
            scale=float(np.sqrt(z[n:].var(axis=0).mean()))
            def probe(name,zz):
                score(name,zz[:n]@v)
                # One fixed L2 penalty. Use a single scalar scale to preserve rotations.
                a=(zz-zz[n:].mean(0))/scale
                lr=LogisticRegression(C=1.,solver='lbfgs',tol=1e-8,max_iter=2000)
                lr.fit(a[n:],y[n:])
                score('refit_'+name,lr.decision_function(a[:n]))
            score('archived',pred['p'].ravel())
            probe('intact',z)
            for key,cols in [('marker',mark),('control',ctrl)]:
                sub=w[:,cols]
                assert np.linalg.matrix_rank(sub)==3
                q=np.linalg.qr(sub)[0]
                probe(key+'_inputs',z-xx[:,cols]@sub.T)
                altered=z-(z@q)@q.T
                np.testing.assert_allclose(altered@q,0,atol=1e-9)
                probe(key+'_span',altered)
            # Same random bases in the three conditions of each fold and seed.
            rng=np.random.default_rng(20261212+fold*3+seed)
            q=np.linalg.qr(rng.normal(size=(32,50,3)))[0]
            vv=v[None,:]-np.einsum('ijk,ik->ij',q,np.einsum('ijk,j->ik',q,v))
            rnd=z[:n]@vv.T
            for d,m in masks.items():
                random_ap=[float(ap(y[:n][m],a[m])) for a in rnd.T]
                values={k:t[d] for k,t in scores.items()}
                assert abs(values['intact']-values['archived'])<1e-4
                rows.append(dict(fold=fold,seed=seed,condition=arm,donor=str(d),n=int(m.sum()),positive=int(y[:n][m].sum()),
                         max_probability_error=float(err),min_over_max_other_singular=ratio,
                         marker_max_cos=dict(zip(meta['gene_symbol'][genes][mark].tolist(),abs(cos).max(axis=1).tolist())),
                         ap=values,random_ap=random_ap))
            print(unit.name,fold,round(err,8),flush=True)
assert len(rows)==72 and len(seen)==8
(out/'direction_results.json').write_text(json.dumps(dict(rows=rows,source_sha256=files,script_sha256=sha(Path(__file__))),indent=1)+'\n')
