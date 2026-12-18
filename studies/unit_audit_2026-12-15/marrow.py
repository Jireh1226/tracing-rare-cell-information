"""Original 40-seed cDC2 study. No fitting. Test effects on the two cell groups'
own marker-panel reconstruction when replacing one of eight coordinates at a time.
Also count shared activation in the separate 256-unit ReLU classifier when saved.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='2'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import hashlib,json
from scipy import sparse
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
out=Path(__file__).resolve().parent
root=Path('primary_resolution_2026-11-15')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as fh:
        for chunk in iter(lambda:fh.read(1048576),b''):h.update(chunk)
    return h.hexdigest()
receipt=json.loads((root/'FITS_DONE.json').read_text())
fits={x['run']:x for x in receipt['fits']}
rd={x['source_run']:x for x in receipt['readouts']}
assert len(fits)==360 and len(rd)==240
obs=pd.read_csv('data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
labels=obs.AuthorCellType.to_numpy()
dn=obs.donor_id.to_numpy()
seen=set()
rows=[]
for f in range(3):
    data=Path('data/processed')/f'fold_{f}'
    meta=json.loads((data/'manifest.json').read_text())
    X=sparse.load_npz(data/'expression_log1p.npz')
    part=np.load(data/'partitions.npz')
    assert sha(data/'expression_log1p.npz')==meta['expression_sha256']
    assert sha(data/'partitions.npz')==meta['partitions_sha256']
    mean=np.load(data/'training_reference_mean.npy').astype(float)
    idx=part['test']
    assert not set(dn[idx])&(seen|set(dn[part['train']])|set(dn[part['validation']]))
    seen.update(dn[idx])
    idx=idx[np.isin(labels[idx],['cDC2','Pre-cDC'])]
    pos=labels[idx]=='cDC2'
    donors=[dn[idx]==v for v in meta['test_donors']]
    markers=[np.array(meta['panel_local'][k]) for k in ['cDC2','Pre-cDC']]
    assert len(markers[0])==len(markers[1])==20
    xx=X[idx]
    panels=[xx[:,cols].toarray().astype(float) for cols in markers]
    for seed in range(10000,10040):
        for arm in ('high','low','weighted'):
            name=f'f{f}_s{seed}_d8_{arm}_relu'
            unit=root/'fits'/name
            model=np.load(unit/'selected.npz')
            assert fits[str(unit)]['selected_sha256']==sha(unit/'selected.npz')
            w,b=model['W'].astype(float),model['b'].astype(float)
            Wm=w[:,markers[0]]
            dim=((Wm**2).sum(0)**2)/(((w@w.T)@Wm)*Wm).sum(0)
            z=xx.astype(float)@w.T
            center=w@mean
            # Each donor contributes one error per test and panel. Scale each
            # by that panel's squared error of predicting the training mean.
            bydonor=[dict() for _ in donors]
            for j,(which,cols) in enumerate(zip((pos,~pos),markers)):
                pre=z@w[:,cols]+b[cols]
                pred=np.maximum(pre,0)
                er=((pred-panels[j])**2).mean(1)
                base=((mean[cols]-panels[j])**2).mean(1)
                lost=np.stack([((np.maximum(pre+(center[i]-z[:,i,None])*w[i,cols],0)-panels[j])**2).mean(1)-er for i in range(8)],axis=1)
                for r,don in zip(bydonor,donors):
                    m=which&don
                    assert m.any() and base[m].mean()>0
                    r[['cdc','precursor'][j]]=dict(n=int(m.sum()),mse=float(er[m].mean()),ref=float(base[m].mean()),
                          lost=(lost[m].mean(0)/base[m].mean()).tolist())
            if arm!='weighted':
                folder=root/'readouts'/name
                assert sha(folder/'scores.npz')==rd[str(unit)]['scores_sha256']
                nn=np.load(folder/'mlp.npz')
                sc=np.load(folder/'scaler.npz')
                scaled=((np.asarray(xx@model['W'].T,dtype=np.float32)-sc['mean'])/sc['std']).astype(np.float32)
                h=np.maximum(scaled@nn['0.weight'].T+nn['0.bias'],0)
                assert h.shape[1]==256
                s=h@nn['2.weight'].ravel()+nn['2.bias'].item()
                ref=np.load(folder/'scores.npz')['mlp'][idx]
                np.testing.assert_allclose(s,ref,rtol=1e-5,atol=1e-4)
                for r,don in zip(bydonor,donors):
                    rates=[(h[don&m]>0).mean(0) for m in (pos,~pos)]
                    r.update(on=[float(x.sum()) for x in rates],shared=float(rates[0]@rates[1]),
                             majority=int(np.sum((rates[0]>.5)&(rates[1]>.5))),
                             ap=float(average_precision_score(pos[don],ref[don])))
            rows.append(dict(fold=f,seed=seed,arm=arm,donors=bydonor,A=float(dim.mean())))
    print('verified fold',f,'count',len(rows),flush=True)
assert len(seen)==8 and len(rows)==360
(out/'marrow.json').write_text(json.dumps(dict(rows=rows,receipt_sha=sha(root/'FITS_DONE.json'),script_sha=sha(Path(__file__))),allow_nan=False)+'\n')
