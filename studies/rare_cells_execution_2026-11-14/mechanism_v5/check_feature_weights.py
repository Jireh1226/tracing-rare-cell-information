"""Post-run consistency check against saved original objective weights."""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amendment_v2'))
from common import guard,save,digest,now


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);root=guard(p.parse_args().root)
    obs=pd.read_csv(root/'data/raw/hca_observations.csv.gz',index_col=0,low_memory=False)
    labels=obs.AuthorCellType.to_numpy();rows=[]
    for f in range(3):
        for s in range(5):
            path=root/f'data/processed/fold_{f}/samples_seed_{s}.npz';a=np.load(path)
            reconstructed=np.where(labels[a['low']]=='cDC2',10.,.95/.995)
            error=float(np.max(np.abs(a['weights']-reconstructed)))
            np.testing.assert_allclose(a['weights'],reconstructed,atol=1e-7,rtol=0)
            rows.append(dict(fold=f,seed=s,max_error=error,sample_sha256=digest(path)))
    out=HERE/'feature_importance/SAVED_WEIGHT_CHECK.json';assert not out.exists()
    save(out,dict(status='passed',utc=now(),records=rows,scope='savedfloat32 versus reconstructedfloat64 objective weights'))
