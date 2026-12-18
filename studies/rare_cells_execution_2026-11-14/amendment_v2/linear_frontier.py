"""Training-only affine weight sweep; all outcomes reported, none selected."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from common import digest,guard,now,save
from decoder_controls import affine_fit


def run(root):
    out=root/'amendment_v2/linear_frontier';out.mkdir(parents=True,exist_ok=True)
    if (out/'SUMMARY.json').exists():raise RuntimeError('Retain completed frontier')
    fits=json.loads((root/'results/main_fits_v1/SUMMARY.json').read_text())['fits']
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels,donors=obs.AuthorCellType.to_numpy(),obs.donor_id.to_numpy()
    records=[];start=time.monotonic()
    for fold in range(3):
        folder=root/f'data/processed/fold_{fold}';x=sparse.load_npz(folder/'expression_log1p.npz').astype(float)
        parts=np.load(folder/'partitions.npz');meta=json.loads((folder/'manifest.json').read_text())
        markers=np.array(meta['panel_local']['cDC2']);genes=pd.read_csv(folder/'genes.csv',index_col=0)
        test=parts['test'];truth=x[test][:,markers].toarray()
        for fit in [r for r in fits if r['fold']==fold]:
            a=np.load(root/fit['run']/'checkpoint_0400.npz');W,b=a['W'].astype(float),a['b'].astype(float)
            rows=np.load(folder/f"samples_seed_{fit['seed']}.npz")[fit['condition']]
            y=x[rows][:,markers].toarray();z=x[rows]@W.T;zt=x[test]@W.T
            target=labels[rows]=='cDC2';share=target.mean()
            pre=zt@W[:,markers]+b[markers]
            preds={'original':np.maximum(pre,0) if fit['model']=='relu' else pre}
            for goal in [.005,.05,.5]:
                weights=np.where(target,goal/share,(1-goal)/(1-share))
                c,bias,diag=affine_fit(z,y,weights)
                affine=zt@c+bias
                preds[f'affine_{goal}']=affine;preds[f'clipped_{goal}']=np.maximum(affine,0)
            identity={k:fit[k] for k in ['fold','seed','width','model','condition']}
            for decoder,pred in preds.items():
                for donor in meta['test_donors']:
                    for population in ['cDC2','non_cDC2']:
                        mask=(donors[test]==donor)&((labels[test]=='cDC2') if population=='cDC2' else (labels[test]!='cDC2'))
                        mse=np.square(pred[mask]-truth[mask]).mean(0)
                        for k,j in enumerate(markers):records.append(identity|{'donor':donor,'population':population,
                            'decoder':decoder,'gene_id':str(genes.index[j]),'gene':str(genes.gene_symbols.iloc[j]),'mse':mse[k]})
            print(json.dumps({'frontier':fit['run']}),flush=True)
    pd.DataFrame(records).to_csv(out/'donor_gene_errors.csv',index=False)
    save(out/'SUMMARY.json',{'status':'complete','utc':now(),'seconds':time.monotonic()-start,'fits':len(fits),
        'script_sha256':digest(__file__),'spec_sha256':digest(Path(__file__).with_name('LINEAR_FRONTIER_ADDENDUM.md'))})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    with threadpool_limits(limits=2):run(guard(a.root))
