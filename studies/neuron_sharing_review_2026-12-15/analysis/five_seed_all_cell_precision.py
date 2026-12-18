from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, math, itertools
from scipy import stats
P=PROJECT/'rare_cells_execution_2026-11-14/analysis_v1/RESULTS.json'
D=json.load(open(P)); R=D['records']; print('status',D['status'],'records',len(R)); r=R[0]; print({k:(v if not isinstance(v,(dict,list)) else type(v).__name__) for k,v in r.items()}); dn=next(iter(r['donors'].values())); print(list(dn['identification'].keys()), dn['identification']['mlp'])
from collections import Counter
print(Counter((x['width'],x['condition'],x['model']) for x in R))
A=['high','low','weighted']
def fl(x):
    S=np.array(list(itertools.product([1,-1],repeat=len(x)))); return float((np.abs(S@x)>=abs(x.sum())-1e-12).mean())
for w in sorted({x['width'] for x in R}):
    for m in sorted({x['model'] for x in R}):
        for fam in ['linear','mlp']:
            for key in ['all_cell_AP','AP']:
                v={}
                for x in R:
                    if x['width']!=w or x['model']!=m: continue
                    q=[d['identification'][fam].get(key) for d in x['donors'].values()]
                    if any(z is None for z in q): continue
                    v[(x['fold'],x['seed'],x['condition'])]=np.mean(q)
                ks=sorted({k[:2] for k in v if all(k[:2]+(a,) in v for a in A)})
                if not ks: continue
                B=np.array([[v[k+(a,)] for a in A] for k in ks]); d1,d2=B[:,1]-B[:,0],B[:,2]-B[:,1]
                print(f"d={w:<4} decoder={m:7s} classifier={fam:7s} {key:12s} "+' '.join(f'{z:.3f}' for z in B.mean(0))+f" | rarity {d1.mean():+.3f} up {(d1>0).sum()}/{len(d1)} p={fl(d1):.4f} | weighting {d2.mean():+.3f} dn {(d2<0).sum()}/{len(d2)} p={fl(d2):.4f}")
