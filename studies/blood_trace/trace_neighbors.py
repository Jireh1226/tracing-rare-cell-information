"""Pair identical held-out queries and reference identities across models. Run alongside probe_directions.py."""
from pathlib import Path
import hashlib,json
import numpy as np
out=Path(__file__).resolve().parent
base=Path('reproduction_20261118/output/hao/cell_tracking')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files={}
def load(p):
    files[str(p)]=sha(p)
    with np.load(p) as obj:
        return dict(obj)
rows=[]
for fold in range(4):
    folder=base/f'fold{fold}'
    ids=load(folder/'identities.npz')
    assert not set(ids['query_id'])&set(ids['reference_id'])
    lab=ids['reference_label']
    q=ids['query_label']
    dn=ids['query_donor']
    assert len(set(ids['reference_id']))==len(lab)
    def get(name):
        nn=load(folder/name/'neighbors_original.npz')['indices']
        rec=load(folder/name/'cell_metrics_original.npz')
        assert nn.shape==(len(q),50)
        assert (np.diff(np.sort(nn,axis=1),axis=1)>0).all()
        np.testing.assert_allclose((lab[nn[:,:15]]==q[:,None]).mean(1),rec['purity15'])
        return nn[:,:15],rec['centroid_margin']
    raw=get('expression')
    for seed in range(3):
        model={'raw':raw,**{c:get(f'relu_{seed}_{c}') for c in ['high','low','weighted']}}
        for donor in np.unique(dn):
            for target in np.unique(q):
                mask=(dn==donor)&(q==target)
                if not mask.any():continue
                res={}
                for key,(a,u) in model.items():
                    mat=a[mask]
                    res[key]=dict(same=float((lab[mat]==target).mean()),margin=float(u[mask].mean()))
                    for ref,(b,v) in model.items():
                        if key==ref:continue
                        overlap=(mat[:,:,None]==b[mask,None,:]).any(axis=2).sum(axis=1)
                        res[key][ref]=float(overlap.mean())
                rows.append(dict(fold=fold,donor=str(donor),seed=seed,target=str(target),cells=int(mask.sum()),means=res))
(out/'neighborhood_results.json').write_text(json.dumps(dict(script_sha256=sha(Path(__file__)),source_sha256=files,rows=rows),indent=1)+'\n')
