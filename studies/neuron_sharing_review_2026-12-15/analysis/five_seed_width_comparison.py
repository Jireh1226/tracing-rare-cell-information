from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; PROJECT=ROOT.parent
import json, numpy as np, math, itertools
from scipy import stats
P=PROJECT/'rare_cells_execution_2026-11-14/analysis_v1/RESULTS.json'; R=json.load(open(P))['records']; A=['high','low','weighted']
def arr(w,m,fam,key='all_cell_AP'):
    v={(x['fold'],x['seed'],x['condition']):np.mean([d['identification'][fam][key] for d in x['donors'].values()]) for x in R if x['width']==w and x['model']==m}; ks=sorted({k[:2] for k in v}); return ks,np.array([[v[k+(a,)] for a in A] for k in ks])
def ci(x): h=stats.t.ppf(.975,len(x)-1)*x.std(ddof=1)/math.sqrt(len(x)); return f'{x.mean():+.3f} [{x.mean()-h:+.3f}, {x.mean()+h:+.3f}]'
for fam in ['linear','mlp']:
    k8,b8=arr(8,'relu',fam); k1,b1=arr(128,'relu',fam); assert k8==k1
    d8,d1=b8[:,1]-b8[:,0],b1[:,1]-b1[:,0]; w8,w1=b8[:,2]-b8[:,1],b1[:,2]-b1[:,1]; print(fam,'width 8 rarity',ci(d8),'| width 128 rarity',ci(d1),'| difference',ci(d8-d1),'lower at 8 in',int((d8<d1).sum()),'/15 || weighting width 8',ci(w8),'| width 128',ci(w1),'| difference',ci(w8-w1),int((w8>w1).sum()),'/15')
    # by donor: average over seeds, then compare
    don={}
    for x in R:
        if x['model']!='relu': continue
        for n,d in x['donors'].items(): don.setdefault((n,x['width'],x['condition']),[]).append(d['identification'][fam]['all_cell_AP'])
    names=sorted({k[0] for k in don}); print('   donors (8): high/low/weighted at d=8 and d=128')
    for n in names: print('    ',n,[round(np.mean(don[(n,8,a)]),3) for a in A],[round(np.mean(don[(n,128,a)]),3) for a in A])
    print('   donors falling at 8:',sum(np.mean(don[(n,8,'low')])<np.mean(don[(n,8,'high')]) for n in names),'recovering:',sum(np.mean(don[(n,8,'weighted')])>np.mean(don[(n,8,'low')]) for n in names),'| falling at 128:',sum(np.mean(don[(n,128,'low')])<np.mean(don[(n,128,'high')]) for n in names))
    print('   8 donors equal weight: d=8',[round(np.mean([np.mean(don[(n,8,a)]) for n in names]),3) for a in A],' d=128',[round(np.mean([np.mean(don[(n,128,a)]) for n in names]),3) for a in A])
