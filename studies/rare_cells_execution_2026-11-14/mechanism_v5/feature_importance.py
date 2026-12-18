"""Training-only squared-error importance accounting, without fitting."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import guard,save,digest,now


def moments(x,weights,types):
    x=np.asarray(x,float);weights=np.asarray(weights,float);types=np.asarray(types)
    w=weights/weights.sum();mu=w@x
    energy=w@np.square(x);variance=w@np.square(x-mu)
    within=np.zeros(x.shape[1]);between=np.zeros(x.shape[1]);bytype={}
    for label in np.unique(types):
        ix=types==label;mass=w[ix].sum();mean=(w[ix]@x[ix])/mass
        a=w[ix]@np.square(x[ix]-mean);b=mass*np.square(mean-mu)
        within+=a;between+=b
        bytype[str(label)]=dict(mass=float(mass),energy=w[ix]@np.square(x[ix]),
            centered=w[ix]@np.square(x[ix]-mu),within=a,between=b,mean=mean,
            n=int(ix.sum()),detections=(x[ix]>0).sum(0))
    np.testing.assert_allclose(variance,within+between,atol=1e-11)
    np.testing.assert_allclose(energy,variance+mu**2,atol=1e-11)
    return dict(mean=mu,energy=energy,variance=variance,within=within,between=between,bytype=bytype)


def rows_for(x,w,types,names,identity,all_energy,all_variance):
    m=moments(x,w,types);target=m['bytype']['cDC2'];out=[]
    for j,gene in enumerate(names):
        e,v=m['energy'][j],m['variance'][j]
        out.append(identity|dict(gene=gene,n=len(x),target_n=target['n'],target_mass=target['mass'],
            detection_rate=float(np.mean(x[:,j]>0)),target_detection_fraction=float(target['detections'][j]/max(1,(x[:,j]>0).sum())),
            energy=e,variance=v,within_type=m['within'][j],between_type=m['between'][j],
            target_energy=target['energy'][j],target_centered=target['centered'][j],
            target_within=target['within'][j],target_between=target['between'][j],
            target_energy_fraction=target['energy'][j]/e if e>0 else np.nan,
            target_variance_fraction=target['centered'][j]/v if v>0 else np.nan,
            all_gene_energy_fraction=e/all_energy,all_gene_variance_fraction=v/all_variance))
    return out


def run(root):
    out=HERE/'feature_importance';out.mkdir(exist_ok=False)
    paths=[Path(__file__),HERE/'FEATURE_IMPORTANCE_SPEC.md',root/'data/raw/hca_observations.csv.gz']
    for f in range(3):
        paths += [root/f'data/processed/fold_{f}'/n for n in ['expression_log1p.npz','manifest.json','genes.csv']]
        paths += [root/f'data/processed/fold_{f}/samples_seed_{s}.npz' for s in range(5)]
    hashes={str(p.relative_to(root)):digest(p) for p in paths};save(out/'START.json',dict(utc=now(),input_hashes=hashes))
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels=obs.AuthorCellType.to_numpy();donors=obs.donor_id.to_numpy();records=[];bydonor=[]
    for f in range(3):
        data=root/f'data/processed/fold_{f}';matrix=sparse.load_npz(data/'expression_log1p.npz').astype(float)
        meta=json.loads((data/'manifest.json').read_text());markers=np.array(meta['panel_local']['cDC2'])
        genes=pd.read_csv(data/'genes.csv',index_col=0).gene_symbols.to_numpy()[markers]
        for s in range(5):
            samples=np.load(data/f'samples_seed_{s}.npz')
            for c in ['high','low','weighted']:
                rr=samples['high' if c=='high' else 'low'];xx=matrix[rr];lab=labels[rr];dd=donors[rr]
                assert set(dd)<=set(meta['train_donors'])
                w=np.ones(len(rr)) if c!='weighted' else np.where(lab=='cDC2',10.,.95/.995)
                np.testing.assert_allclose(w.mean(),1)
                energy=np.asarray(xx.power(2).T@w/w.sum()).ravel();mean=np.asarray(xx.T@w/w.sum()).ravel()
                variance=energy-mean**2;xp=xx[:,markers].toarray();ident=dict(fold=f,seed=s,condition=c)
                records+=rows_for(xp,w,lab,genes,ident,energy.sum(),variance.sum())
                for d in np.unique(dd):
                    use=dd==d;xd=xx[use];wd=w[use]
                    en=np.asarray(xd.power(2).T@wd/wd.sum()).ravel();mu=np.asarray(xd.T@wd/wd.sum()).ravel()
                    bydonor+=rows_for(xp[use],wd,lab[use],genes,ident|dict(donor=d),en.sum(),(en-mu**2).sum())
    pd.DataFrame(records).to_csv(out/'markers.csv',index=False);pd.DataFrame(bydonor).to_csv(out/'donors.csv',index=False)
    assert all(digest(root/p)==h for p,h in hashes.items())
    save(out/'SUMMARY.json',dict(status='complete',utc=now(),input_hashes=hashes,rows=len(records),
        output_hashes={n:digest(out/n) for n in ['markers.csv','donors.csv']},scope='training-only descriptive accounting'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    with threadpool_limits(limits=2):run(guard(p.parse_args().root))
