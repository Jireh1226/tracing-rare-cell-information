"""Do the very same target cells change rank and centroid margin? No threshold selection."""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.stats import spearmanr
path=Path(__file__).resolve().parent
root=Path('reproduction_20261118/output/hao')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files={}
def load(p):
    files[str(p)]=sha(p)
    with np.load(p) as obj:return dict(obj)
rows=[]
arms=['raw','high','low','weighted']
for f in range(4):
    folder=root/'cell_tracking'/f'fold{f}'
    ids=load(folder/'identities.npz')
    full=root/f'full_labels_fold{f}'
    rawsplit=load(full/'split.npz')
    codesplit=load(root/'rarity_mechanism'/f'fold{f}'/'split.npz')
    for k in ('training_cells','validation_cells','test_cells','genes'):
        np.testing.assert_array_equal(rawsplit[k],codesplit[k])
    raw=load(full/'predictions_expression_gdT.npz')
    mask=ids['query_label']=='gdT'
    for d in np.unique(ids['query_donor']):
        use=mask&(ids['query_donor']==d)
        a={}
        for c in arms:
            pairs=[]
            for s in range(3):
                unit='expression' if c=='raw' else f'relu_{s}_{c}'
                record=load(folder/unit/'cell_metrics_original.npz')
                data=raw if c=='raw' else load(root/'rarity_mechanism'/f'fold{f}'/unit/'predictions_gdT_logistic.npz')
                for k in ('cell_id','donor','y'):
                    np.testing.assert_array_equal(raw[k],data[k])
                pos=(data['donor']==d)&(data['y']==1)
                neg=(data['donor']==d)&(data['y']==0)
                np.testing.assert_array_equal(data['cell_id'][pos],ids['query_id'][use])
                score=data['p'].ravel()
                ref=np.sort(score[neg])
                rank=sum(np.searchsorted(ref,score[pos],side=side) for side in ('left','right'))/(2*len(ref))
                pairs.append([rank,record['centroid_margin'][use]])
            a[c]=np.mean(pairs,axis=0)
        for src,dst in [('raw','high'),('raw','low'),('raw','weighted'),('high','low'),('low','weighted')]:
            r,m=a[dst]-a[src]
            down=r < -1e-12
            smaller=m < -1e-12
            rows.append(dict(donor=str(d),fold=f,src=src,dst=dst,n=len(r),fewer_outranked=int(sum(down)),
                      more_outranked=int(sum(r>1e-12)),smaller_margin=int(sum(smaller)),
                      both_fell=int(sum(smaller&down)),rank_smaller_margin=int(sum(smaller&(r>1e-12))),
                      rho=float(spearmanr(r,m).statistic),start=float(a[src][0].mean()),end=float(a[dst][0].mean())))
assert len(rows)==40
(path/'rank_results.json').write_text(json.dumps(dict(rows=rows,source_sha256=files,script_sha256=sha(Path(__file__))),indent=1)+'\n')
