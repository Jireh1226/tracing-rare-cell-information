from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, math
from scipy import stats
B=str(ROOT/'results')+'/'; A=['high','low','weighted']; nd={0:3,1:2,2:3}; R=json.load(open(B+'jarvis_eval3.json'))['archive']; S=sorted({r['seed'] for r in R}); h=lambda x:stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x))
by={(r['fold'],r['seed'],r['arm']):r for r in R}
def show(label,get,k=3):
    v=np.array([[np.mean([get(by[(f,s,a)])[j] for f in range(3) for j in range(nd[f])]) for a in A] for s in S]); r,w,e=v[:,1]-v[:,0],v[:,2]-v[:,1],v[:,2]-v[:,0]
    print(f"{label:52s} {v[:,0].mean():.{k}f} {v[:,1].mean():.{k}f} {v[:,2].mean():.{k}f} | rarity {r.mean():+.{k}f} [{r.mean()-h(r):+.{k}f},{r.mean()+h(r):+.{k}f}] seeds down {(r<0).sum()}/40 | weighting {w.mean():+.{k}f} [{w.mean()-h(w):+.{k}f},{w.mean()+h(w):+.{k}f}] seeds up {(w>0).sum()}/40 | equal share {e.mean():+.{k}f} [{e.mean()-h(e):+.{k}f},{e.mean()+h(e):+.{k}f}]")
print('forty original seeds, eight donors weighted equally')
show('AP vs all marrow, logistic 500 labels',lambda r:[x['ap'] for x in r['lr500']]); show('AP vs precursors, logistic 500 labels',lambda r:[x['ap_pre'] for x in r['lr500']]); show('AP vs all marrow, logistic all labels',lambda r:[x['ap'] for x in r['lrall']])
show('share of top-n list that is cDC2',lambda r:[x['top'] for x in r['lr500']]); show('share of top-n list that is CD14 mono',lambda r:[x['top_mono'] for x in r['lr500']])
show('15 nearest neighbours that are cDC2',lambda r:[x['own'] for x in r['nn']]); show('15 nearest neighbours that are CD14 mono',lambda r:[x['mono'] for x in r['nn']]); show('15 nearest neighbours that are precursors',lambda r:[x['pre'] for x in r['nn']])
show('discriminant separation from CD14 mono (SD)',lambda r:r['gap']['CD14 Mono']['fisher'],2); show('discriminant separation from precursors (SD)',lambda r:r['gap']['Pre-cDC']['fisher'],2); show('discriminant separation from all other cells (SD)',lambda r:r['gap']['rest']['fisher'],2)
show('best single unit, gap from all other cells (SD)',lambda r:r['gap']['rest']['test'],2); show('best single unit, gap from CD14 mono (SD)',lambda r:r['gap']['CD14 Mono']['test'],2)
